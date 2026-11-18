"""Sub-step 3a runner: FedAvg (plain PyTorch reference) on the four C-MAPSS nodes, compared with the
local-only and pooled results of Step 2.

Run (after `python -m loader.prep` and the Step 2 run F):
    PYTHONPATH=src python -m federation.run_fedavg --seeds 3 --dropout 0.3 --weight-decay 1e-4 --lr 3e-4 --tag _F
    PYTHONPATH=src python -m federation.run_fedavg --quick     # 1 seed, 2 rounds: smoke test only
The training settings must be the same as in the baseline run that is compared against
(default baseline file: results/runs/cnn_local_vs_pooled_3seeds_F.json, setting D).
Prints numbers only; writes results/runs/fedavg_<n>seeds<tag>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import run_cnn, trivial
from baselines.run_cnn import DEFAULT_OUT, _fmt, cnn_config_for, load_nodes
from federation import analysis, fedavg
from loader.prep import NodeData
from models import train as T
from models.cnn1d import CNNConfig

DEFAULT_BASELINE = DEFAULT_OUT / "cnn_local_vs_pooled_3seeds_F.json"


def _fed(runs: list[dict], target: str, split: str, metric: str) -> np.ndarray:
    return np.array([r["on"][target][split][metric] for r in runs], dtype=float)


def summary_table(fed_runs: list[dict], nodes: dict[str, NodeData], base_runs: list[dict] | None = None) -> pd.DataFrame:
    """Per node, on its own test engines (capped labels): trivial, local-only, FedAvg, pooled."""
    rows = []
    for s, node in nodes.items():
        triv = trivial.baseline_for_node(node)
        row = {"subset": s, "trivial_rmse": round(triv["test"]["rmse"], 2)}
        if base_runs:
            row["local_rmse"] = _fmt(run_cnn._collect(base_runs, s, s, "test", "rmse"))
        row["fedavg_rmse"] = _fmt(_fed(fed_runs, s, "test", "rmse"))
        if base_runs:
            row["pooled_rmse"] = _fmt(run_cnn._collect(base_runs, "pooled", s, "test", "rmse"))
        row["trivial_score_median"] = round(triv["test"]["score_median"], 1)
        if base_runs:
            row["local_score_median"] = _fmt(run_cnn._collect(base_runs, s, s, "test", "score_median"), 1)
        row["fedavg_score_median"] = _fmt(_fed(fed_runs, s, "test", "score_median"), 1)
        if base_runs:
            row["pooled_score_median"] = _fmt(run_cnn._collect(base_runs, "pooled", s, "test", "score_median"), 1)
        row["fedavg_best_round"] = round(float(np.mean([r["best_round"] for r in fed_runs])), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def validation_table(fed_runs: list[dict], nodes: dict[str, NodeData], base_runs: list[dict] | None = None) -> pd.DataFrame:
    """Per node, own validation windows: RMSE on all windows and on degradation windows only
    (true RUL below the cap), for FedAvg and, if given, for the Step 2 models."""
    rows = []
    for s in nodes:
        row = {"subset": s}
        if base_runs:
            row["local_val_degradation"] = _fmt(run_cnn._collect(base_runs, s, s, "val_deg", "rmse"))
        row["fedavg_val_all"] = _fmt(_fed(fed_runs, s, "val", "rmse"))
        row["fedavg_val_degradation"] = _fmt(_fed(fed_runs, s, "val_deg", "rmse"))
        if base_runs:
            row["pooled_val_degradation"] = _fmt(run_cnn._collect(base_runs, "pooled", s, "val_deg", "rmse"))
        rows.append(row)
    return pd.DataFrame(rows)


def curve_table(fed_runs: list[dict]) -> pd.DataFrame:
    """Pooled validation RMSE (cycles) after each round, mean over the seeds that ran that round."""
    n = max(len(r["val_rmse"]) for r in fed_runs)
    vals = [float(np.mean([r["val_rmse"][i] for r in fed_runs if len(r["val_rmse"]) > i])) for i in range(n)]
    return pd.DataFrame({"pooled_val_rmse": vals}, index=pd.RangeIndex(1, n + 1, name="round")).round(2)


def _baseline_is_usable(base_runs, nodes) -> bool:
    """The Step 2 file must come from a run that already stored the degradation-only validation
    numbers and the median score (run F or later)."""
    try:
        s = next(iter(nodes))
        on = base_runs[0]["local"][s]["on"][s]
        return "val_deg" in on and "score_median" in on["test"]
    except (KeyError, IndexError, TypeError):
        return False


def main(
    processed_dir: Path | None = None,
    out_dir: Path | None = None,
    n_seeds: int = 3,
    fcfg: fedavg.FedConfig = fedavg.FedConfig(),
    tcfg: T.TrainConfig = T.TrainConfig(),
    ccfg: CNNConfig | None = None,
    dropout: float = 0.0,
    baseline: Path | None = None,
    tag: str = "",
    diagnostics: bool = False,
) -> Path:
    nodes = load_nodes(processed_dir)
    ccfg = ccfg or cnn_config_for(nodes, CNNConfig(dropout=dropout))
    seeds = list(range(n_seeds))
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    t0 = time.time()
    runs = fedavg.run_experiment(nodes, seeds, fcfg, tcfg, ccfg, log=log, diagnostics=diagnostics)
    log(f"done in {time.time() - t0:.0f} s")

    baseline = Path(baseline or DEFAULT_BASELINE)
    base_runs = json.loads(baseline.read_text())["runs"] if baseline.is_file() else None
    if base_runs is not None and not _baseline_is_usable(base_runs, nodes):
        print(f"NOTE: {baseline.name} lacks the newer metrics (run F or later is needed); ignoring it.", file=sys.stderr)
        base_runs = None

    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fedavg_{n_seeds}seeds{tag}.json"
    path.write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fed_config": dataclasses.asdict(fcfg),
                "train_config": dataclasses.asdict(tcfg),
                "cnn_config": dataclasses.asdict(ccfg),
                # the file NAME, not its absolute path: the run JSONs are tracked in git, so a
                # stored absolute path would be both machine-specific and a local path leak
                "baseline_file": baseline.name if base_runs else None,
                "seeds": seeds,
                "runs": runs,
            },
            indent=1,
        )
    )

    print("# FedAvg (plain PyTorch reference) vs local-only vs pooled (numbers only)\n")
    print(f"seeds: {seeds}; up to {fcfg.rounds} rounds, {fcfg.local_epochs} local epoch(s) per round, "
          f"batch {tcfg.batch_size}, lr {tcfg.lr}, weight decay {tcfg.weight_decay}, dropout {ccfg.dropout}, "
          f"patience {tcfg.patience} rounds; mean ± std over seeds\n")
    if base_runs is None:
        print(f"NOTE: baseline file {baseline} not found: local-only and pooled columns are left out.\n")
    else:
        print(f"local-only and pooled numbers are read from {baseline.name}; they are only comparable if it "
              "was run with the same training settings.\n")
    print("## Own-node test engines (capped labels; RMSE in cycles, NASA score as median per engine)\n")
    print(summary_table(runs, nodes, base_runs).to_string(index=False))
    print("\n## Own-node validation windows: FedAvg on all windows and on degradation windows only\n")
    print(validation_table(runs, nodes, base_runs).to_string(index=False))
    print("\n## Pooled validation RMSE per round (cycles; mean over seeds)\n")
    print(curve_table(runs).to_string())
    if diagnostics:
        min_round = 3
        print(f"\n## Per-client update analysis (validation data only; rounds {min_round} and later; mean ± std over seeds)\n")
        print(analysis.client_table(runs, min_round).to_string(index=False))
        print("\nCosine similarity between clients' updates (row, column), mean over rounds and seeds:\n")
        print(analysis.cosine_matrix(runs, min_round).to_string())
        print("\nOne-round counterfactual: validation RMSE of the aggregate WITHOUT the row's node minus the full aggregate\n"
              "(positive = leaving that node out makes the column's node worse; negative = better):\n")
        print(analysis.influence_table(runs, min_round).to_string())
    print(f"\nFull results: {path} (git-ignored)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 rounds: smoke test only")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--baseline", default=None, help="JSON of the Step 2 run to compare with")
    ap.add_argument("--tag", default="")
    ap.add_argument("--diagnostics", action="store_true", help="also print the per-client update analysis")
    a = ap.parse_args()
    tcfg = T.TrainConfig()
    for field, value in (("lr", a.lr), ("weight_decay", a.weight_decay), ("patience", a.patience)):
        if value is not None:
            tcfg = dataclasses.replace(tcfg, **{field: value})
    fcfg = fedavg.FedConfig()
    if a.rounds:
        fcfg = dataclasses.replace(fcfg, rounds=a.rounds)
    if a.local_epochs:
        fcfg = dataclasses.replace(fcfg, local_epochs=a.local_epochs)
    if a.quick:
        main(n_seeds=1, fcfg=dataclasses.replace(fcfg, rounds=2), tcfg=tcfg, dropout=a.dropout,
             baseline=a.baseline, tag=a.tag or "_quick", diagnostics=a.diagnostics)
    else:
        main(n_seeds=a.seeds, fcfg=fcfg, tcfg=tcfg, dropout=a.dropout, baseline=a.baseline, tag=a.tag,
             diagnostics=a.diagnostics)
