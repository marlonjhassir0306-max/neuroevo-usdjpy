"""Compara las campeonas de un experimento con el azar, en validación.

Prueba A: redes con pesos aleatorios. Prueba B: copias de la misma campeona con
sus decisiones corridas en el tiempo. La conclusión es solo sobre la candidata.

Ejemplo:
    python scripts/random_test.py --config configs/exp003.yaml
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from neuroevo.backtest import Costs, fixed_decisions, run_backtest
from neuroevo.evaluate import json_number, percentile_rank, shifted_decisions, summarize
from neuroevo.fitness import Market
from neuroevo.network import network_policy, random_population
from neuroevo.rules import load_rules
from neuroevo.training import load_market

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 125  # agentes por tanda: limita la memoria
COLUMNS = ["net_return", "trades"]


def simulate_networks(genomes: np.ndarray, market: Market, costs: Costs) -> pd.DataFrame:
    policy = network_policy(genomes, market.features)
    result = run_backtest(market.candles, policy, len(genomes), costs, market.mask)
    return summarize(result, market.candles.index)[COLUMNS]


def simulate_shifts(
    position: np.ndarray, shifts: np.ndarray, market: Market, costs: Costs
) -> pd.DataFrame:
    decide = fixed_decisions(shifted_decisions(position, shifts))
    result = run_backtest(market.candles, decide, len(shifts), costs, market.mask)
    return summarize(result, market.candles.index)[COLUMNS]


def compare(value: float, rivals: pd.DataFrame) -> dict:
    """Dónde queda `value` entre los retornos de los rivales."""
    returns = rivals["net_return"].to_numpy()
    return {
        "percentile": json_number(percentile_rank(value, returns)),
        "rivals_mean": json_number(returns.mean()),
        "rivals_std": json_number(returns.std(ddof=1)),
        "rivals_p95": json_number(np.percentile(returns, 95)),
        "rivals_median_trades": json_number(rivals["trades"].median()),
    }


def plot(value: float, tests: list[tuple[str, np.ndarray, float]], path: Path) -> None:
    """Un histograma por prueba, con la candidata marcada."""
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for axis, (title, rivals, percentile) in zip(axes, tests):
        axis.hist(rivals * 100, bins=40, color="#257de0", edgecolor="white", linewidth=0.8)
        axis.axvline(value * 100, color="#f47230", linewidth=2)
        axis.margins(y=0.18)
        axis.annotate(f"Candidata: {value * 100:+.1f} %\nPercentil {percentile:.1f}",
                      (value * 100, 0.98), xycoords=("data", "axes fraction"),
                      xytext=(-6, 0), textcoords="offset points", ha="right", va="top")
        axis.set_title(title, loc="left", fontsize=11, color=ink)
        axis.set_xlabel("Retorno neto en validación (%)")
        axis.set_ylabel("Rivales")
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    costs = Costs(**config["costs"])
    source = ROOT / "experiments" / config["source"]
    candidate = json.loads((source / "results.json").read_text(encoding="utf-8"))[
        "candidate_seed"]
    saved = np.load(source / "champions.npz")
    seeds, champions = saved["seeds"].tolist(), saved["genomes"]

    rules = load_rules(ROOT / config["session_rules"])
    market = load_market(ROOT / "data" / "processed", config["pair"], config["timeframe"],
                         "val", rules)
    result = run_backtest(market.candles, network_policy(champions, market.features),
                          len(champions), costs, market.mask)
    table = summarize(result, market.candles.index)

    network_rng, shift_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(config["seed"]).spawn(2))
    genomes = random_population(
        config["random_networks"]["count"], network_rng, config["random_networks"]["initial_sigma"])
    low = config["time_shifts"]["min_candles"]
    shifts = shift_rng.integers(
        low, len(market.candles) - low + 1, config["time_shifts"]["count"])

    with ProcessPoolExecutor(config["workers"]) as pool:
        network_jobs = [pool.submit(simulate_networks, genomes[i:i + CHUNK], market, costs)
                        for i in range(0, len(genomes), CHUNK)]
        shift_jobs = [[pool.submit(simulate_shifts, result.position[:, k], shifts[i:i + CHUNK],
                                   market, costs) for i in range(0, len(shifts), CHUNK)]
                      for k in range(len(seeds))]
        networks = pd.concat([job.result() for job in network_jobs])
        copies = [pd.concat([job.result() for job in jobs]) for jobs in shift_jobs]

    runs = []
    for k, seed in enumerate(seeds):
        value = float(table["net_return"].iloc[k])
        runs.append({"seed": seed, "candidate": seed == candidate,
                     "net_return": json_number(value), "trades": int(table["trades"].iloc[k]),
                     "random_networks": compare(value, networks),
                     "time_shifts": compare(value, copies[k])})

    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(ROOT / config["session_rules"], folder / "session_rules.yaml")
    text = json.dumps({"candidate_seed": candidate, "runs": runs}, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    k = seeds.index(candidate)
    plot(float(table["net_return"].iloc[k]), [
        ("A. Contra 1000 redes con pesos aleatorios", networks["net_return"].to_numpy(),
         runs[k]["random_networks"]["percentile"]),
        ("B. Contra sus propias decisiones corridas en el tiempo",
         copies[k]["net_return"].to_numpy(), runs[k]["time_shifts"]["percentile"]),
    ], folder / "random_test.png")
    print(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()
