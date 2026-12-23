"""Entrena redes con el algoritmo genético y guarda el experimento.

La red final de cada semilla (la campeona) se elige solo con desarrollo. La
validación se mide después y no interviene en ninguna elección.

Ejemplo:
    python scripts/train.py --config configs/exp001.yaml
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

from neuroevo.backtest import Costs, run_backtest
from neuroevo.data import AGGREGATED_MINUTES, load_candles
from neuroevo.evaluate import json_number, summarize
from neuroevo.features import WARMUP, price_features
from neuroevo.fitness import (
    FitnessConfig, Market, ParallelFitness, consecutive_windows, sample_windows,
)
from neuroevo.ga import GAConfig, elite_indices, evolve
from neuroevo.network import network_policy, random_population
from neuroevo.rules import execution_mask, load_rules

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def load_markets(config: dict) -> tuple[Market, Market]:
    """Desarrollo y validación. Validación usa el final de desarrollo como historia."""
    pair, timeframe = config["pair"], config["timeframe"]
    minutes = AGGREGATED_MINUTES[timeframe]
    rules = load_rules(ROOT / config["session_rules"])
    dev, val = (load_candles(PROCESSED, pair, timeframe, p) for p in ("dev", "val"))
    dev_m15, val_m15 = (load_candles(PROCESSED, pair, "M15", p) for p in ("dev", "val"))
    return (
        Market(dev, price_features(dev, minutes), execution_mask(dev, minutes, rules, dev_m15)),
        Market(val, price_features(val, minutes, history=dev),
               execution_mask(val, minutes, rules, pd.concat([dev_m15, val_m15]))),
    )


def train_seed(
    seed: int, dev: Market, score_dev: ParallelFitness, ga: GAConfig, sigma: float, every: int
) -> tuple[np.ndarray, list[dict], dict[int, np.ndarray]]:
    """Un entrenamiento: población final, historial y fotos de la élite."""
    # Tres fuentes de azar separadas: cambiar un operador no cambia las ventanas.
    start_rng, window_rng, ga_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    history: list[dict] = []
    snapshots: dict[int, np.ndarray] = {}
    trades_per_network = np.empty(0)

    def evaluate(genomes: np.ndarray, generation: int) -> np.ndarray:
        nonlocal trades_per_network
        windows = sample_windows(dev.candles.index, score_dev.config, window_rng, WARMUP)
        result = score_dev(genomes, windows)
        trades_per_network = result.trades.mean(axis=0)
        return result.score

    def observe(generation: int, genomes: np.ndarray, score: np.ndarray) -> None:
        elite = elite_indices(score, ga.elites)
        history.append({
            "seed": seed, "generation": generation,
            "median_score": np.median(score), "elite_score": score[elite].mean(),
            "median_trades": np.median(trades_per_network),
            "elite_trades": trades_per_network[elite].mean(),
        })
        if generation % every == 0 or generation == ga.generations - 1:
            snapshots[generation] = genomes[elite]
        if generation % 50 == 0:
            print(f"  gen {generation}: mediana {np.median(score):+.4f}, "
                  f"élite {score[elite].mean():+.4f}", flush=True)

    genomes = random_population(ga.population, start_rng, sigma)
    return evolve(genomes, evaluate, ga, ga_rng, observe), history, snapshots


def full_period(genomes: np.ndarray, market: Market, first: int, costs: Costs) -> list[dict]:
    """Métricas de cada red en un solo backtest continuo del periodo."""
    part = market.window(slice(first, None))
    result = run_backtest(
        part.candles, network_policy(genomes, part.features), len(genomes), costs, part.mask)
    table = summarize(result, part.candles.index).astype(float)
    shares = {name: (result.position == side).mean(axis=0)
              for name, side in (("long_share", 1), ("short_share", -1))}
    return [{name: json_number(value) for name, value in row.items()}
            for row in table.assign(**shares).to_dict("records")]


def plot(history: pd.DataFrame, curve: pd.DataFrame, min_trades: int, path: Path) -> None:
    """Tres gráficas: nota y operaciones por generación, y desarrollo contra validación."""
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

    def lines(axis, table: pd.DataFrame, columns: dict[str, tuple[str, str]], scale: float):
        for column, (label, color) in columns.items():
            by_seed = table.pivot(index="generation", columns="seed", values=column) * scale
            axis.plot(by_seed, color=color, alpha=0.25, linewidth=0.8)
            axis.plot(by_seed.mean(axis=1), color=color, linewidth=2, label=label)

    lines(axes[0], history, {"median_score": ("Mediana de la población", "#257de0"),
                             "elite_score": ("Élite (5 mejores)", "#f47230")}, 100)
    lines(axes[1], history, {"median_trades": ("Mediana de la población", "#257de0"),
                             "elite_trades": ("Élite (5 mejores)", "#f47230")}, 1)
    lines(axes[2], curve, {"dev": ("Desarrollo", "#00b894"),
                           "val": ("Validación", "#6a4ce2")}, 100)
    axes[1].set_yscale("log")
    axes[1].set_yticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    axes[1].minorticks_off()
    axes[1].axhline(min_trades, color=muted, linewidth=1, linestyle=":")
    titles = ("Nota en las 4 ventanas de cada generación (%)",
              f"Operaciones por ventana (punteado: mínimo de {min_trades})",
              "Nota de la élite en todo el periodo (%)")
    for axis, title in zip(axes, titles):
        axis.set_title(title, loc="left", fontsize=11, color=ink)
        axis.set_xlabel("Generación")
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.spines[:].set_visible(False)
        axis.legend(frameon=False, loc="best")
    for axis in (axes[0], axes[2]):
        axis.axhline(0, color=muted, linewidth=1)
    figure.suptitle("Línea gruesa: promedio de las semillas. Líneas finas: cada semilla.",
                    x=0.005, ha="left", fontsize=9, color=muted)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ga, fitness = GAConfig(**config["ga"]), FitnessConfig(**config["fitness"])
    costs, workers = Costs(**config["costs"]), config["workers"]

    dev, val = load_markets(config)
    dev_windows = consecutive_windows(dev.candles.index, fitness, WARMUP)
    val_windows = consecutive_windows(val.candles.index, fitness)
    history, curve, champions, runs = [], [], [], []
    with (ParallelFitness(dev, fitness, costs, workers) as score_dev,
          ParallelFitness(val, fitness, costs, workers) as score_val):
        for seed in config["seeds"]:
            started = time.perf_counter()
            print(f"Semilla {seed}", flush=True)
            final, records, snapshots = train_seed(
                seed, dev, score_dev, ga, config["network"]["initial_sigma"],
                config["snapshot_every"])
            history += records

            # La campeona: la mejor de la última población en todo desarrollo.
            on_dev = score_dev(final, dev_windows)
            best = int(on_dev.score.argmax())
            champions.append(final[best])
            on_val = score_val(final[best:best + 1], val_windows)
            runs.append({
                "seed": seed,
                "dev_fitness": json_number(on_dev.score[best]),
                "val_fitness": json_number(on_val.score[0]),
                "dev_window_returns": [json_number(r) for r in on_dev.returns[:, best]],
                "val_window_returns": [json_number(r) for r in on_val.returns[:, 0]],
            })

            # Solo para mirar: la élite a lo largo del entrenamiento.
            elites = np.concatenate(list(snapshots.values()))
            for name, score, windows in (("dev", score_dev, dev_windows),
                                         ("val", score_val, val_windows)):
                means = score(elites, windows).score.reshape(len(snapshots), -1).mean(axis=1)
                curve += [{"seed": seed, "generation": g, "period": name, "score": m}
                          for g, m in zip(snapshots, means)]
            print(f"  campeona: dev {runs[-1]['dev_fitness']:+.4f}, "
                  f"val {runs[-1]['val_fitness']:+.4f} "
                  f"({time.perf_counter() - started:.0f} s)", flush=True)

    genomes = np.array(champions)
    for name, market, first in (("dev", dev, WARMUP), ("val", val, 0)):
        for run, metrics in zip(runs, full_period(genomes, market, first, costs)):
            run[name] = metrics
    candidate = max(runs, key=lambda run: run["dev_fitness"])["seed"]
    results = {"candidate_seed": candidate, "dev_windows": len(dev_windows),
               "val_windows": len(val_windows), "runs": runs}

    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(ROOT / config["session_rules"], folder / "session_rules.yaml")
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    np.savez(folder / "champions.npz", seeds=np.array(config["seeds"]), genomes=genomes)
    history_table = pd.DataFrame(history)
    history_table.to_csv(folder / "history.csv", index=False, float_format="%.6f",
                         lineterminator="\n")
    curve_table = pd.DataFrame(curve).pivot(
        index=["seed", "generation"], columns="period", values="score").reset_index()
    curve_table.to_csv(folder / "dev_vs_val.csv", index=False, float_format="%.6f",
                       lineterminator="\n")
    plot(history_table, curve_table, fitness.min_trades, folder / "training.png")
    print(f"Candidata: semilla {candidate}. Guardado en {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
