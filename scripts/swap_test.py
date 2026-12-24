"""Vuelve a medir campeonas y referencias en validación, con el swap incluido.

Ejemplo:
    python scripts/swap_test.py --config configs/exp008.yaml
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from neuroevo.backtest import BacktestResult, Costs, fixed_decisions, run_backtest
from neuroevo.baselines import buy_and_hold, ema_cross
from neuroevo.data import load_candles
from neuroevo.evaluate import json_number, summarize
from neuroevo.fitness import Market
from neuroevo.network import network_policy, random_population
from neuroevo.rules import load_rules
from neuroevo.swap import add_swap, load_rate_gap, swap_per_candle
from neuroevo.training import load_market

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CHUNK = 125
COLUMNS = ["net_return", "sharpe", "sharpe_error", "max_drawdown", "trades"]


def with_fees(
    result: BacktestResult, index: pd.DatetimeIndex, gap: pd.Series, fees: list[float]
) -> pd.DataFrame:
    """Métricas de cada agente sin swap y con cada comisión del bróker."""
    tables = [summarize(result, index)[COLUMNS].assign(case="no_swap")]
    for fee in fees:
        table = summarize(
            add_swap(result, swap_per_candle(index, gap, fee)), index)[COLUMNS]
        tables.append(table.assign(case=f"fee_{fee:g}"))
    return pd.concat(tables).reset_index()


def simulate_networks(
    genomes: np.ndarray, market: Market, costs: Costs, gap: pd.Series, fees: list[float]
) -> pd.DataFrame:
    result = run_backtest(market.candles, network_policy(genomes, market.features),
                          len(genomes), costs, market.mask)
    return with_fees(result, market.candles.index, gap, fees)


def by_case(table: pd.DataFrame, agent: int = 0) -> dict:
    own = table[table["agent"] == agent].set_index("case")[COLUMNS].astype(float)
    return {case: {k: json_number(v) for k, v in row.items()} for case, row in own.iterrows()}


def gate(candidate: dict, hold: dict, ema: dict, random_p95: float, limits: dict) -> dict:
    """Los criterios de la Puerta 1, uno por uno."""
    value = candidate["net_return"]
    checks = {
        "net_return_positive": value > 0,
        "sharpe": candidate["sharpe"] > limits["min_sharpe"],
        "beats_buy_and_hold": value > hold["net_return"],
        "beats_ema_cross": value > ema["net_return"],
        "beats_random_p95": value > random_p95,
        "enough_trades": candidate["trades"] >= limits["min_trades"],
    }
    return {**checks, "passes": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    config_path = parser.parse_args().config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    costs, rules = Costs(**config["costs"]), load_rules(ROOT / config["session_rules"])
    main_fee = config["swap"]["broker_fee"]
    fees = [main_fee, *config["swap"]["other_fees"]]
    gap = load_rate_gap(ROOT / "data" / "raw" / "rates")

    results = {}
    with ProcessPoolExecutor(config["workers"]) as pool:
        for timeframe, source in config["sources"].items():
            market = load_market(PROCESSED, config["pair"], timeframe, "val", rules)
            candles, index = market.candles, market.candles.index
            folder = ROOT / "experiments" / source
            candidate = json.loads((folder / "results.json").read_text(encoding="utf-8"))[
                "candidate_seed"]
            saved = np.load(folder / "champions.npz")
            seeds = saved["seeds"].tolist()

            champions = simulate_networks(saved["genomes"], market, costs, gap, fees)
            hold = with_fees(run_backtest(
                candles, fixed_decisions(buy_and_hold(len(candles))), costs=costs),
                index, gap, fees)
            history = load_candles(PROCESSED, config["pair"], timeframe, "dev")
            ema = with_fees(run_backtest(
                candles, fixed_decisions(ema_cross(candles, 20, 50, history)), costs=costs,
                mask=market.mask), index, gap, fees)

            # La misma semilla que random_test.py: son exactamente las mismas redes.
            rng = np.random.default_rng(np.random.SeedSequence(config["seed"]).spawn(2)[0])
            genomes = random_population(config["random_networks"]["count"], rng,
                                        config["random_networks"]["initial_sigma"])
            jobs = [pool.submit(simulate_networks, genomes[i:i + CHUNK], market, costs, gap, fees)
                    for i in range(0, len(genomes), CHUNK)]
            rivals = pd.concat([job.result() for job in jobs])
            random_p95 = rivals.groupby("case")["net_return"].quantile(0.95)

            section = {
                "candidate_seed": candidate,
                "champions": {str(seed): by_case(champions, k) for k, seed in enumerate(seeds)},
                "buy_and_hold": by_case(hold), "ema_cross": by_case(ema),
                "random_p95": {case: json_number(v) for case, v in random_p95.items()},
            }
            own = section["champions"][str(candidate)]
            section["gate"] = {
                case: gate(own[case], section["buy_and_hold"][case], section["ema_cross"][case],
                           float(random_p95[case]), config["gate"]) for case in own}
            results[timeframe] = section

    results = {"decision_case": f"fee_{main_fee:g}", **results}
    folder = ROOT / "experiments" / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, folder / "config.yaml")
    shutil.copyfile(ROOT / config["session_rules"], folder / "session_rules.yaml")
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Guardado en {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
