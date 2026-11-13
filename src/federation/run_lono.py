"""Leave-one-node-out (LONO) experiments: what happens when one node does not take part?

For each held-out node h, train on the other three nodes, with
  - FedAvg (the plain-PyTorch reference of fedavg.py), and
  - pooled centralized training (the same model and settings as the pooled model of Step 2),
and evaluate on ALL four nodes. The held-out node is not used at all: not for training, not for
choosing the round or the epoch.

Two questions are answered from the same runs:
  1. Unseen node: how does a model that never saw node h do on node h, against the same method
     trained with h, and against the model trained on h alone (local-only)?
  2. Influence: removing node j changes the error on node k by
         delta(j, k) = RMSE_k(without j) - RMSE_k(all nodes).
     Negative: j was hurting k. Positive: j was helping k. The diagonal is the cost to node j of
     not taking part. Each difference is paired by seed.
Running the same analysis for FedAvg and for pooled training separates what comes from FedAvg's
mechanics from what comes from the mixture of data.

Run (needs `python -m loader.prep` and the runs F of Step 2 and 3a for the all-node references):
    PYTHONPATH=src python -m federation.run_lono --only FD003 --seeds 3 --dropout 0.3 --weight-decay 1e-4 --lr 3e-4 --tag _F
    PYTHONPATH=src python -m federation.run_lono --seeds 3 --dropout 0.3 --weight-decay 1e-4 --lr 3e-4 --tag _F
Test engines are used only to report the final numbers. Prints numbers only; writes
results/runs/lono_<n>seeds<tag>.json (git-ignored).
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
from baselines.run_cnn import DEFAULT_OUT, cnn_config_for, load_nodes
from federation import fedavg
from loader import cmapss
from loader.prep import NodeData
from models import train as T
from models.cnn1d import CNNConfig

DEFAULT_BASELINE = DEFAULT_OUT / "cnn_local_vs_pooled_3seeds_F.json"
DEFAULT_FEDAVG_ALL = DEFAULT_OUT / "fedavg_3seeds_F.json"


# ------------------------------------------------------------------ running
def pooled_without(nodes: dict[str, NodeData], others: list[str], seed: int, tcfg: T.TrainConfig, ccfg: CNNConfig) -> dict:
    """Pooled centralized training on the nodes in `others`; evaluated on every node."""
    X, y, Xv, yv = run_cnn.pool([nodes[s] for s in others])
    model, info = run_cnn._fit(X, y, Xv, yv, seed, tcfg, ccfg)
    return {"fit": info, "on": {t: run_cnn.evaluate_on_node(model, nodes[t]) for t in nodes}}


def run_lono(nodes, seeds, fcfg: fedavg.FedConfig, tcfg: T.TrainConfig, ccfg: CNNConfig,
             held_out: list[str] | None = None, log=None) -> list[dict]:
    held = list(held_out) if held_out else list(nodes)
    unknown = [h for h in held if h not in nodes]
    if unknown:
        raise ValueError(f"unknown nodes {unknown}")
    runs = []
    for seed in seeds:
        rec = {"seed": seed, "fedavg": {}, "pooled": {}}
        for h in held:
            others = [s for s in nodes if s != h]
            t0 = time.time()
            res, _ = fedavg.run_fedavg(nodes, dataclasses.replace(fcfg, seed=seed), tcfg, ccfg, participants=others)
            rec["fedavg"][h] = res
            rec["pooled"][h] = pooled_without(nodes, others, seed, tcfg, ccfg)
            if log:
                log(f"seed {seed}, without {h}: done in {time.time() - t0:.0f} s")
        runs.append(rec)
    return runs


# ------------------------------------------------------------------ tables
def _fmt(values, digits=2, signed=False) -> str:
    v = np.asarray(values, dtype=float)
    mean = f"{v.mean():+.{digits}f}" if signed else f"{v.mean():.{digits}f}"
    return f"{mean} ± {v.std(ddof=0):.{digits}f}"


def _by_seed(runs: list[dict], getter) -> dict[int, dict]:
    return {r["seed"]: getter(r) for r in runs}


def reference_rmse(fed_all_runs: list[dict] | None, base_runs: list[dict] | None, subsets) -> dict:
    """Own-node test RMSE per seed of the all-node runs: {'fedavg': {seed: {node: rmse}}, 'pooled': {...}, 'local': {...}}."""
    ref = {}
    if fed_all_runs:
        ref["fedavg"] = _by_seed(fed_all_runs, lambda r: {k: r["on"][k]["test"]["rmse"] for k in subsets})
    if base_runs:
        ref["pooled"] = _by_seed(base_runs, lambda r: {k: r["centralized"]["on"][k]["test"]["rmse"] for k in subsets})
        ref["local"] = _by_seed(base_runs, lambda r: {k: r["local"][k]["on"][k]["test"]["rmse"] for k in subsets})
    return ref


def unseen_table(lono_runs: list[dict], nodes: dict[str, NodeData], ref: dict) -> pd.DataFrame:
    """Per held-out node h, test RMSE on h (capped labels): trivial, local-only, and each method
    trained with h ('all') and without h ('without')."""
    held = list(lono_runs[0]["fedavg"])
    rows = []
    for h in held:
        triv = trivial.baseline_for_node(nodes[h])
        row = {"held_out": h, "trivial": round(triv["test"]["rmse"], 2)}
        if "local" in ref:
            row["local_only"] = _fmt([ref["local"][r["seed"]][h] for r in lono_runs if r["seed"] in ref["local"]])
        if "fedavg" in ref:
            row["fedavg_all"] = _fmt([ref["fedavg"][r["seed"]][h] for r in lono_runs if r["seed"] in ref["fedavg"]])
        row["fedavg_without"] = _fmt([r["fedavg"][h]["on"][h]["test"]["rmse"] for r in lono_runs])
        if "pooled" in ref:
            row["pooled_all"] = _fmt([ref["pooled"][r["seed"]][h] for r in lono_runs if r["seed"] in ref["pooled"]])
        row["pooled_without"] = _fmt([r["pooled"][h]["on"][h]["test"]["rmse"] for r in lono_runs])
        rows.append(row)
    return pd.DataFrame(rows)


def influence_table(lono_runs: list[dict], ref: dict, subsets, method: str) -> pd.DataFrame:
    """delta(j, k) = RMSE_k(method without j) - RMSE_k(method with all nodes), own-node test RMSE,
    paired by seed, mean ± std over seeds. Row 'without j', column k."""
    if method not in ref:
        raise ValueError(f"no all-node reference for {method}")
    held = list(lono_runs[0][method])
    data = {}
    for j in held:
        data[f"without {j}"] = {}
        for k in subsets:
            diffs = [
                r[method][j]["on"][k]["test"]["rmse"] - ref[method][r["seed"]][k]
                for r in lono_runs
                if r["seed"] in ref[method]
            ]
            data[f"without {j}"][k] = _fmt(diffs, 2, signed=True) if diffs else "n/a"
    return pd.DataFrame(data).T[list(subsets)]


# ------------------------------------------------------------------ command line
def _load_runs(path: Path | None, default: Path):
    p = Path(path or default)
    return json.loads(p.read_text())["runs"] if p.is_file() else None


def main(
    processed_dir: Path | None = None,
    out_dir: Path | None = None,
    n_seeds: int = 3,
    fcfg: fedavg.FedConfig = fedavg.FedConfig(),
    tcfg: T.TrainConfig = T.TrainConfig(),
    ccfg: CNNConfig | None = None,
    dropout: float = 0.0,
    only: list[str] | None = None,
    baseline: Path | None = None,
    fedavg_all: Path | None = None,
    tag: str = "",
) -> Path:
    nodes = load_nodes(processed_dir)
    ccfg = ccfg or cnn_config_for(nodes, CNNConfig(dropout=dropout))
    seeds = list(range(n_seeds))
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    runs = run_lono(nodes, seeds, fcfg, tcfg, ccfg, held_out=only, log=log)

    base_runs = _load_runs(baseline, DEFAULT_BASELINE)
    fed_all = _load_runs(fedavg_all, DEFAULT_FEDAVG_ALL)
    ref = reference_rmse(fed_all, base_runs, list(nodes))

    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"lono_{n_seeds}seeds{tag}.json"
    path.write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "fed_config": dataclasses.asdict(fcfg),
                "train_config": dataclasses.asdict(tcfg),
                "cnn_config": dataclasses.asdict(ccfg),
                "held_out": only or list(nodes),
                "seeds": seeds,
                "runs": runs,
            },
            indent=1,
        )
    )

    subsets = list(nodes)
    print("# Leave-one-node-out: FedAvg and pooled training without one node (numbers only)\n")
    print(f"seeds: {seeds}; settings as in the all-node runs they are compared with "
          f"(lr {tcfg.lr}, weight decay {tcfg.weight_decay}, dropout {ccfg.dropout}, patience {tcfg.patience}); "
          "own-node test RMSE in cycles, capped labels; mean ± std over seeds\n")
    if not ref:
        print("NOTE: no all-node reference files found: the 'all' columns and the influence tables are left out.\n")
    print("## Held-out node: error on the node that did NOT take part in training\n")
    print(unseen_table(runs, nodes, ref).to_string(index=False))
    for method, name in (("fedavg", "FedAvg"), ("pooled", "pooled training")):
        if method in ref:
            print(f"\n## Influence on {name}: RMSE on column's node without the row's node, minus with all nodes\n"
                  "(negative = the removed node was hurting that node; positive = it was helping; diagonal = cost of not taking part)\n")
            print(influence_table(runs, ref, subsets, method).to_string())
    print(f"\nFull results: {path} (git-ignored)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="+", choices=list(cmapss.SUBSETS), default=None,
                    help="hold out only these nodes (default: each node in turn)")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 rounds, 2 epochs: smoke test only")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--fedavg-all", default=None)
    ap.add_argument("--tag", default="")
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
    n_seeds, tag = a.seeds, a.tag
    if a.quick:
        n_seeds, tag = 1, a.tag or "_quick"
        fcfg = dataclasses.replace(fcfg, rounds=2)
        tcfg = dataclasses.replace(tcfg, epochs=2)
    main(n_seeds=n_seeds, fcfg=fcfg, tcfg=tcfg, dropout=a.dropout, only=a.only,
         baseline=a.baseline, fedavg_all=a.fedavg_all, tag=tag)
