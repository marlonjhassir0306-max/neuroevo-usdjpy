"""Evaluación final de la candidata (Fase 5.4). El test se abre una sola vez.

Sin opciones es un ensayo: usa validación y debe repetir un experimento anterior.
Con `--open-test` abre el test sellado, y solo si:
    - todo el código está guardado en git y subido a GitHub;
    - todavía no existe un resultado del test.

Ejemplo:
    python scripts/final_test.py --config configs/exp012.yaml
"""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from neuroevo.backtest import BacktestResult, Costs, fixed_decisions, run_backtest
from neuroevo.baselines import buy_and_hold, ema_cross
from neuroevo.evaluate import (
    daily_returns, gate, json_number, market_return, percentile_rank, summarize, tide_and_skill,
    trading_day,
)
from neuroevo.fitness import Market
from neuroevo.network import network_policy, random_population
from neuroevo.rules import load_rules
from neuroevo.swap import add_swap
from neuroevo.training import load_history, load_market

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CHUNK = 125
METRICS = ["net_return", "sharpe", "sharpe_error", "max_drawdown", "trades", "win_rate",
           "profit_factor", "exposure"]


def git(*command: str) -> str:
    return subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def check_ready_to_open(folder: Path) -> str:
    """Impide abrir el test dos veces o sin constancia previa. Devuelve el commit."""
    if (folder / "results.json").exists():
        raise SystemExit("El test ya se abrió: no se evalúa otra vez (PLAN.md §8)")
    if git("status", "--porcelain"):
        raise SystemExit("Hay cambios sin commit: primero se registra todo, luego se abre")
    git("fetch", "--quiet")
    commit = git("rev-parse", "HEAD")
    if commit != git("rev-parse", "@{upstream}"):
        raise SystemExit("El commit no está en GitHub: súbelo antes de abrir el test")
    return commit


def load_candidate(source: Path, seed: int) -> np.ndarray:
    """La campeona congelada, comprobando que sea la candidata de su experimento."""
    results = json.loads((source / "results.json").read_text(encoding="utf-8"))
    if results["candidate_seed"] != seed:
        raise ValueError(f"La candidata de {source.name} no es la semilla {seed}")
    saved = np.load(source / "champions.npz")
    return saved["genomes"][saved["seeds"].tolist().index(seed)][None]


def random_returns(genomes: np.ndarray, market: Market, costs: Costs) -> np.ndarray:
    result = market.run(network_policy(genomes, market.features), len(genomes), costs)
    return result.equity[-1] - 1


def metrics(result: BacktestResult, market: Market) -> dict:
    row = summarize(result, market.candles.index).iloc[0].astype(float)
    tide, skill = tide_and_skill(result, market.candles, market.swap.carry())
    return {name: json_number(row[name]) for name in METRICS} | {
        "tide": json_number(tide[0]), "skill": json_number(skill[0])}


def evaluate(config: dict, partition: str, rates: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Resultados, capital diario y operaciones de la candidata."""
    costs, rules = Costs(**config["costs"]), load_rules(ROOT / config["session_rules"])
    pair, timeframe = config["pair"], config["timeframe"]
    market = load_market(PROCESSED, pair, timeframe, partition, rules, rates,
                         config["swap"]["broker_fee"], unlock_sealed=partition == "test")
    candles, index = market.candles, market.candles.index

    champion = load_candidate(
        ROOT / "experiments" / config["candidate"]["source"], config["candidate"]["seed"])
    history = load_history(PROCESSED, pair, timeframe, partition)
    # Buy & hold no sigue las reglas de horario: compra una vez y no vuelve a entrar.
    hold = run_backtest(candles, fixed_decisions(buy_and_hold(len(candles))), costs=costs)
    runs = {
        "candidate": market.run(network_policy(champion, market.features), 1, costs),
        "buy_and_hold": add_swap(hold, market.swap),
        "ema_cross": market.run(
            fixed_decisions(ema_cross(candles, 20, 50, history)), 1, costs),
    }

    # Las mismas redes al azar de EXP-007 y EXP-008.
    rng = np.random.default_rng(np.random.SeedSequence(config["seed"]).spawn(2)[0])
    networks = config["random_networks"]
    genomes = random_population(networks["count"], rng, networks["initial_sigma"])
    with ProcessPoolExecutor(config["workers"]) as pool:
        jobs = [pool.submit(random_returns, genomes[i:i + CHUNK], market, costs)
                for i in range(0, len(genomes), CHUNK)]
        rivals = np.concatenate([job.result() for job in jobs])

    table = {name: metrics(run, market) for name, run in runs.items()}
    p95 = json_number(np.quantile(rivals, 0.95))
    own = table["candidate"]
    results = {
        "partition": partition,
        "period": [f"{index[0]:%Y-%m-%d}", f"{index[-1]:%Y-%m-%d}"],
        "market_return": json_number(market_return(candles)),
        "carry": json_number(market.swap.carry()),
        **table,
        "random_networks": {"median": json_number(np.median(rivals)), "p95": p95,
                            "candidate_percentile": percentile_rank(own["net_return"], rivals)},
        "gate": gate(own, table["buy_and_hold"], table["ema_cross"], p95, config["gate"]),
    }
    daily = pd.DataFrame(
        {name: daily_returns(run.equity, index)[:, 0].cumsum() for name, run in runs.items()},
        index=trading_day(index).unique().rename("day"))
    return results, daily, runs["candidate"].trades.drop(columns="agent")


def check_rehearsal(results: dict, reference: Path) -> None:
    """El ensayo debe dar los mismos números que el experimento de referencia."""
    saved = json.loads(reference.read_text(encoding="utf-8"))
    case, saved = saved["decision_case"], saved["H1"]
    expected = {
        "candidate": saved["champions"][str(saved["candidate_seed"])][case],
        "buy_and_hold": saved["buy_and_hold"][case], "ema_cross": saved["ema_cross"][case],
        "random_networks": {"p95": saved["random_p95"][case]}, "gate": saved["gate"][case],
    }
    different = [f"{part}.{name}: {results[part][name]} en lugar de {value}"
                 for part, values in expected.items() for name, value in values.items()
                 if results[part][name] != value]
    if different:
        raise SystemExit("El ensayo NO coincide:\n  " + "\n  ".join(different))
    count = sum(len(values) for values in expected.values())
    print(f"Ensayo correcto: {count} números idénticos a {reference.parent.name}")


def plot(daily: pd.DataFrame, path: Path) -> None:
    """Ganancia acumulada de la candidata y de las referencias."""
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    figure, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for name, label, color in (("buy_and_hold", "Buy & hold", "#257de0"),
                               ("ema_cross", "Cruce EMA", "#00b894"),
                               ("candidate", "Candidata", "#f47230")):
        axis.plot(daily.index, daily[name] * 100, color=color, linewidth=2, label=label)
    axis.axhline(0, color=muted, linewidth=1)
    axis.set_title("Ganancia acumulada, con costos y swap (% del capital inicial)", loc="left",
                   fontsize=11, color=ink)
    axis.grid(axis="y", color=grid, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.legend(frameon=False, loc="best")
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--open-test", action="store_true",
                        help="abre el test sellado, una sola vez")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    folder = ROOT / "experiments" / config["experiment"]

    if args.open_test:
        commit = check_ready_to_open(folder)
        results, daily, trades = evaluate(config, "test", ROOT / "data" / "raw" / "sealed" / "rates")
        results = {"commit": commit, **results}
    else:
        results, daily, trades = evaluate(config, "val", ROOT / "data" / "raw" / "rates")
        check_rehearsal(
            results, ROOT / "experiments" / config["rehearsal_reference"] / "results.json")
        folder = folder / "rehearsal"

    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    shutil.copyfile(args.config, folder / "config.yaml")
    shutil.copyfile(ROOT / config["session_rules"], folder / "session_rules.yaml")
    daily.to_csv(folder / "daily.csv", float_format="%.6f", lineterminator="\n")
    trades.to_csv(folder / "trades.csv", index=False, float_format="%.6f", lineterminator="\n")
    plot(daily, folder / "equity.png")
    print(text)
    print(f"Guardado en {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
