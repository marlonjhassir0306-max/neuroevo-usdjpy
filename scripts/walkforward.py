"""Walk-forward: entrena con unos años, examina en el siguiente y avanza.

Solo usa desarrollo. El examen nunca interviene en la elección de la campeona.

Ejemplo:
    python scripts/walkforward.py --config configs/exp002.yaml
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from neuroevo.backtest import BacktestResult, Costs, fixed_decisions
from neuroevo.baselines import ema_cross
from neuroevo.evaluate import (
    daily_returns, json_number, market_return, sharpe, summarize, tide_and_skill,
)
from neuroevo.features import WARMUP
from neuroevo.fitness import (
    FitnessConfig, Market, ParallelFitness, consecutive_windows, population_fitness,
)
from neuroevo.ga import GAConfig
from neuroevo.network import N_HIDDEN, network_policy
from neuroevo.rules import load_rules
from neuroevo.training import load_market, split_years, train_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def measure(result: BacktestResult, market: Market) -> dict:
    """Métricas de un solo agente en el examen, con marea y habilidad."""
    row = summarize(result, market.candles.index).iloc[0].astype(float)
    carry = 0.0 if market.swap is None else market.swap.carry()
    tide, skill = tide_and_skill(result, market.candles, carry)
    names = ("net_return", "max_drawdown", "sharpe", "trades", "exposure")
    return {name: json_number(row[name]) for name in names} | {
        "tide": json_number(tide[0]), "skill": json_number(skill[0])}


def plot(runs: pd.DataFrame, path: Path) -> None:
    """Nota al entrenar contra examen, y retorno del examen en marea y habilidad."""
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    panels = (
        (axes[0], "Nota de cada campeona (%)",
         {"train_fitness": ("Al entrenar", "#257de0"), "exam_fitness": ("Examen", "#f47230")}),
        (axes[1], "Retorno en el examen, por partes (%)",
         {"tide": ("Marea", "#00b894"), "skill": ("Habilidad", "#6a4ce2")}),
    )
    years = sorted(runs["exam_year"].unique())
    for axis, title, columns in panels:
        for (column, (label, color)), shift in zip(columns.items(), (-0.15, 0.15)):
            x = runs["exam_year"].map(years.index) + shift
            axis.scatter(x, runs[column] * 100, s=64, color=color, edgecolor="white",
                         linewidth=1.5, label=label, zorder=3)
            means = runs.groupby("exam_year")[column].mean() * 100
            positions = np.arange(len(years)) + shift
            axis.hlines(means, positions - 0.12, positions + 0.12, color=color, linewidth=2,
                        zorder=2)
        axis.axhline(0, color=muted, linewidth=1)
        axis.set_xticks(range(len(years)), years)
        axis.set_xlabel("Año del examen")
        axis.set_title(title, loc="left", fontsize=11, color=ink)
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.legend(frameon=False, loc="best")
    figure.suptitle("Cada punto es una semilla; la raya es el promedio.",
                    x=0.005, ha="left", fontsize=9, color=muted)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ga, fitness = GAConfig(**config["ga"]), FitnessConfig(**config["fitness"])
    costs, plan = Costs(**config["costs"]), config["walk_forward"]

    rules = load_rules(ROOT / config["session_rules"])
    swap = {}
    if "swap" in config:  # los experimentos anteriores al ciclo 2 no lo incluyen
        swap = {"rates": ROOT / "data" / "raw" / "rates", **config["swap"]}
    dev = load_market(ROOT / "data" / "processed", config["pair"], config["timeframe"],
                      "dev", rules, **swap)
    ema_targets = ema_cross(dev.candles, 20, 50)

    runs, references, champions = [], [], []
    daily: dict[int, list[np.ndarray]] = {seed: [] for seed in config["seeds"]}
    for year in plan["exam_years"]:
        train_rows, exam_rows = split_years(
            dev.candles.index, year, plan["train_years"], WARMUP)
        train, exam = dev.window(train_rows), dev.window(exam_rows)
        train_windows = consecutive_windows(train.candles.index, fitness)
        exam_windows = consecutive_windows(exam.candles.index, fitness)
        print(f"Examen {year}: entrena {train.candles.index[0]:%Y-%m-%d} a "
              f"{train.candles.index[-1]:%Y-%m-%d} ({len(train_windows)} ventanas), "
              f"examen de {len(exam_windows)} ventanas", flush=True)

        ema_run = exam.run(fixed_decisions(ema_targets[exam_rows]), 1, costs)
        references.append({"exam_year": year,
                           "market_return": json_number(market_return(exam.candles)),
                           "carry": json_number(0.0 if exam.swap is None else exam.swap.carry()),
                           "ema_cross": measure(ema_run, exam)})
        with ParallelFitness(train, fitness, costs, config["workers"]) as score_train:
            for seed in config["seeds"]:
                started = time.perf_counter()
                final, _, _ = train_seed(
                    seed, train, score_train, ga, config["network"]["initial_sigma"],
                    n_hidden=config["network"].get("n_hidden", N_HIDDEN))
                on_train = score_train(final, train_windows)
                best = int(on_train.score.argmax())
                champion = final[best:best + 1]
                champions.append(champion[0])

                on_exam = population_fitness(champion, exam, exam_windows, fitness, costs)
                result = exam.run(network_policy(champion, exam.features), 1, costs)
                daily[seed].append(daily_returns(result.equity, exam.candles.index))
                runs.append({"exam_year": year, "seed": seed,
                             "train_fitness": json_number(on_train.score[best]),
                             "exam_fitness": json_number(on_exam.score[0]),
                             **measure(result, exam)})
                print(f"  semilla {seed}: entrenar {runs[-1]['train_fitness']:+.4f}, "
                      f"examen {runs[-1]['exam_fitness']:+.4f}, "
                      f"habilidad {runs[-1]['skill']:+.4f} "
                      f"({time.perf_counter() - started:.0f} s)", flush=True)

    # Los exámenes de una semilla, uno tras otro, como un solo periodo.
    joined = []
    for seed, parts in daily.items():
        returns = np.concatenate(parts)
        value, error = sharpe(returns)
        joined.append({"seed": seed, "net_return": json_number(returns.sum()),
                       "sharpe": json_number(value[0]), "sharpe_error": json_number(error[0])})

    table = pd.DataFrame(runs)
    skill_by_year = table.groupby("exam_year")["skill"].mean()
    summary = {
        "mean_train_fitness": json_number(table["train_fitness"].mean()),
        "mean_exam_fitness": json_number(table["exam_fitness"].mean()),
        "mean_skill_by_year": {str(y): json_number(v) for y, v in skill_by_year.items()},
        "years_with_positive_skill": int((skill_by_year > 0).sum()),
    }
    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(ROOT / config["session_rules"], folder / "session_rules.yaml")
    text = json.dumps({"summary": summary, "references": references,
                       "joined_exams": joined, "runs": runs}, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    np.savez(folder / "champions.npz", exam_years=table["exam_year"].to_numpy(),
             seeds=table["seed"].to_numpy(), genomes=np.array(champions))
    plot(table, folder / "walkforward.png")
    print(json.dumps(summary, indent=2))
    print(f"Guardado en {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
