"""Sub-steps 2b and 2c: 1D-CNN baselines on the four C-MAPSS nodes.

  2b local-only   one model per node, trained on that node's own training engines
  2c centralized  one model trained on the training windows of all four nodes pooled

Both use the same model, the same training code and the same seeds (src/models), so they
differ only in WHICH data the model sees. Every trained model is evaluated on every node
(a 4 x 4 transfer table, plus the pooled model on each node), which shows how different the
nodes are. Headline numbers are on the TEST engines (the last window of each); validation
numbers are for model selection only (early stopping uses the trained-on node's validation
windows, so the diagonal of the validation numbers is slightly optimistic).

Run (after `python -m loader.prep`):
    PYTHONPATH=src python -m baselines.run_cnn              # 3 seeds, defaults of TrainConfig
    PYTHONPATH=src python -m baselines.run_cnn --quick      # 1 seed, 2 epochs: a smoke test only
Prints numbers only and writes the full results to results/runs/ (git-ignored).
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

from baselines import trivial
from loader import cmapss
from loader.prep import DEFAULT_PROCESSED_DIR, NodeData, load_node
from models import train as T
from models.cnn1d import CNNConfig, build_model
from models.metrics import summarize

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results" / "runs"


# ------------------------------------------------------------------ data helpers
def load_nodes(processed_dir: Path | None = None) -> dict[str, NodeData]:
    processed_dir = Path(processed_dir or DEFAULT_PROCESSED_DIR)
    return {s: load_node(processed_dir / f"{s}.npz") for s in cmapss.SUBSETS}


def pool(nodes: list[NodeData]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training and validation windows of several nodes stacked (what a central server would hold)."""
    return (
        np.concatenate([n.X_train for n in nodes]),
        np.concatenate([n.y_train for n in nodes]),
        np.concatenate([n.X_val for n in nodes]),
        np.concatenate([n.y_val for n in nodes]),
    )


def cnn_config_for(nodes: dict[str, NodeData], base: CNNConfig = CNNConfig()) -> CNNConfig:
    """Take the input shape from the data so that the model always matches the preparation."""
    first = next(iter(nodes.values()))
    return dataclasses.replace(base, n_features=first.X_train.shape[2], window=first.X_train.shape[1])


# ------------------------------------------------------------------ training and evaluation
def _summarize_or_nan(pred: np.ndarray, true: np.ndarray) -> dict:
    if len(true):
        return summarize(pred, true)
    nan = float("nan")
    return {"rmse": nan, "mae": nan, "score": nan, "score_mean": nan, "score_median": nan, "n": 0}


def evaluate_on_node(model, node: NodeData) -> dict:
    """Metrics in cycles on one node.

    val: all validation windows (labels capped, the data used for early stopping).
    val_deg: only validation windows whose TRUE RUL is below the cap (the degradation phase);
             windows above the cap all carry the label 125 and are the easy plateau.
    val_plateau_share: fraction of validation windows with true RUL at or above the cap.
    test: last window of each test engine, capped labels (primary); test_raw: same, true RUL.
    """
    p_val = T.predict(model, node.X_val)
    p_test = T.predict(model, node.X_test)
    degradation = node.y_val_raw < node.config.rul_cap
    return {
        "val": summarize(p_val, node.y_val),
        "val_deg": _summarize_or_nan(p_val[degradation], node.y_val[degradation]),
        "val_plateau_share": float(1.0 - degradation.mean()) if len(degradation) else float("nan"),
        "test": summarize(p_test, node.y_test),
        "test_raw": summarize(p_test, node.y_test_raw),
    }


def _fit(X, y, Xv, yv, seed: int, tcfg: T.TrainConfig, ccfg: CNNConfig):
    model = build_model(ccfg, seed)
    hist = T.fit(model, X, y, Xv, yv, dataclasses.replace(tcfg, seed=seed))
    info = {
        "epochs_run": len(hist["train_loss"]),
        "best_epoch": int(hist["best_epoch"]),
        "stopped_early": bool(hist["stopped_early"]),
        "best_val_rmse": float(min(hist["val_rmse"])) if len(Xv) else float("nan"),
        "train_loss": [float(v) for v in hist["train_loss"]],  # per epoch, scaled target (MSE)
        "val_rmse": [float(v) for v in hist["val_rmse"]],  # per epoch, cycles
    }
    return model, info


def run_seed(nodes: dict[str, NodeData], seed: int, tcfg: T.TrainConfig, ccfg: CNNConfig) -> dict:
    """Train the local models and the pooled model for one seed and evaluate each on every node."""
    out = {"seed": seed, "local": {}, "centralized": {}}
    for s, node in nodes.items():
        model, info = _fit(node.X_train, node.y_train, node.X_val, node.y_val, seed, tcfg, ccfg)
        out["local"][s] = {"fit": info, "on": {t: evaluate_on_node(model, nodes[t]) for t in nodes}}
    X, y, Xv, yv = pool(list(nodes.values()))
    model, info = _fit(X, y, Xv, yv, seed, tcfg, ccfg)
    out["centralized"] = {"fit": info, "on": {t: evaluate_on_node(model, nodes[t]) for t in nodes}}
    return out


def run_experiment(nodes, seeds, tcfg: T.TrainConfig, ccfg: CNNConfig, log=None) -> list[dict]:
    runs = []
    for seed in seeds:
        t0 = time.time()
        runs.append(run_seed(nodes, seed, tcfg, ccfg))
        if log:
            log(f"seed {seed} done in {time.time() - t0:.0f} s")
    return runs


# ------------------------------------------------------------------ tables
def _collect(runs: list[dict], trained: str, target: str, split: str, metric: str) -> np.ndarray:
    vals = []
    for r in runs:
        src = r["centralized"] if trained == "pooled" else r["local"][trained]
        vals.append(src["on"][target][split][metric])
    return np.array(vals, dtype=float)


def _fmt(v: np.ndarray, digits: int = 2) -> str:
    return f"{v.mean():.{digits}f} ± {v.std(ddof=0):.{digits}f}"


def transfer_table(runs: list[dict], subsets, split: str = "test", metric: str = "rmse") -> pd.DataFrame:
    """Rows: what the model was trained on (one node, or 'pooled'). Columns: where it is evaluated.
    Entries: mean ± standard deviation over seeds."""
    rows = {
        trained: {target: _fmt(_collect(runs, trained, target, split, metric)) for target in subsets}
        for trained in [*subsets, "pooled"]
    }
    return pd.DataFrame(rows).T


def summary_table(runs: list[dict], nodes: dict[str, NodeData]) -> pd.DataFrame:
    """Per node, on its own test engines: trivial vs local-only vs pooled."""
    rows = []
    for s, node in nodes.items():
        triv = trivial.baseline_for_node(node)
        rows.append(
            {
                "subset": s,
                "trivial_rmse": round(triv["test"]["rmse"], 2),
                "local_rmse": _fmt(_collect(runs, s, s, "test", "rmse")),
                "pooled_rmse": _fmt(_collect(runs, "pooled", s, "test", "rmse")),
                "trivial_score_median": round(triv["test"]["score_median"], 1),
                "local_score_median": _fmt(_collect(runs, s, s, "test", "score_median"), 1),
                "pooled_score_median": _fmt(_collect(runs, "pooled", s, "test", "score_median"), 1),
                "trivial_raw_rmse": round(triv["test_raw"]["rmse"], 2),
                "local_raw_rmse": _fmt(_collect(runs, s, s, "test_raw", "rmse")),
                "pooled_raw_rmse": _fmt(_collect(runs, "pooled", s, "test_raw", "rmse")),
                "local_best_epoch": round(float(np.mean([r["local"][s]["fit"]["best_epoch"] for r in runs])), 1),
                "pooled_best_epoch": round(float(np.mean([r["centralized"]["fit"]["best_epoch"] for r in runs])), 1),
            }
        )
    return pd.DataFrame(rows)


def validation_table(runs: list[dict], nodes: dict[str, NodeData]) -> pd.DataFrame:
    """Per node, on its own validation windows: how much of the validation set is the plateau at the
    cap, and the RMSE on all windows vs on the degradation windows only (true RUL below the cap)."""
    rows = []
    for s in nodes:
        share = runs[0]["local"][s]["on"][s]["val_plateau_share"]
        rows.append(
            {
                "subset": s,
                "plateau_share": round(share, 3),
                "local_val_all": _fmt(_collect(runs, s, s, "val", "rmse")),
                "local_val_degradation": _fmt(_collect(runs, s, s, "val_deg", "rmse")),
                "pooled_val_all": _fmt(_collect(runs, "pooled", s, "val", "rmse")),
                "pooled_val_degradation": _fmt(_collect(runs, "pooled", s, "val_deg", "rmse")),
            }
        )
    return pd.DataFrame(rows)


def curve_table(runs: list[dict], subsets) -> pd.DataFrame:
    """Validation RMSE (cycles) per epoch, mean over the seeds that ran that epoch.
    Rows: epoch; columns: the model (local per node, pooled). Shows when a model stops improving."""
    cols = {}
    for name in [*subsets, "pooled"]:
        curves = [(r["centralized"] if name == "pooled" else r["local"][name])["fit"]["val_rmse"] for r in runs]
        n = max(len(c) for c in curves)
        cols[name] = [
            float(np.mean([c[e] for c in curves if len(c) > e])) for e in range(n)
        ]
    n_rows = max(len(v) for v in cols.values())
    df = pd.DataFrame({k: v + [float("nan")] * (n_rows - len(v)) for k, v in cols.items()})
    df.index = range(1, n_rows + 1)
    df.index.name = "epoch"
    return df.round(2)


# ------------------------------------------------------------------ command line
def main(
    processed_dir: Path | None = None,
    out_dir: Path | None = None,
    n_seeds: int = 3,
    tcfg: T.TrainConfig = T.TrainConfig(),
    ccfg: CNNConfig | None = None,
    dropout: float = 0.0,
    tag: str = "",
) -> Path:
    nodes = load_nodes(processed_dir)
    ccfg = ccfg or cnn_config_for(nodes, CNNConfig(dropout=dropout))
    seeds = list(range(n_seeds))
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    runs = run_experiment(nodes, seeds, tcfg, ccfg, log=log)

    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"cnn_local_vs_pooled_{n_seeds}seeds{tag}.json"
    path.write_text(
        json.dumps(
            {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "train_config": dataclasses.asdict(tcfg),
                "cnn_config": dataclasses.asdict(ccfg),
                "prep_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in
                                dataclasses.asdict(next(iter(nodes.values())).config).items()},
                "seeds": seeds,
                "runs": runs,
            },
            indent=1,
        )
    )

    subsets = list(nodes)
    print("# 1D-CNN baselines: local-only vs pooled vs trivial (numbers only)\n")
    print(f"seeds: {seeds}; epochs up to {tcfg.epochs}, batch {tcfg.batch_size}, lr {tcfg.lr}, "
          f"weight decay {tcfg.weight_decay}, dropout {ccfg.dropout}, "
          f"patience {tcfg.patience}; mean ± std over seeds (std over only {n_seeds} seed(s))\n")
    print("## Own-node test engines (test = capped labels, the primary scale; raw = uncapped labels)\n")
    print(summary_table(runs, nodes).to_string(index=False))
    print("\n## Transfer: test RMSE, capped labels (rows = trained on, columns = evaluated on)\n")
    print(transfer_table(runs, subsets, "test", "rmse").to_string())
    print("\n## Transfer: test NASA score, median per engine, capped labels (the mean is in the JSON)\n")
    print(transfer_table(runs, subsets, "test", "score_median").to_string())
    print("\n## Validation windows: share at the cap, and RMSE on all windows vs degradation windows only\n")
    print(validation_table(runs, nodes).to_string(index=False))
    print("\n## Validation RMSE per epoch (cycles; mean over seeds; local models are validated on their own node)\n")
    print(curve_table(runs, subsets).to_string())
    print(f"\nFull results: {path} (git-ignored)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds (0, 1, ...)")
    ap.add_argument("--epochs", type=int, default=None, help="max epochs (default: TrainConfig)")
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 epochs: smoke test only")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default: TrainConfig)")
    ap.add_argument("--weight-decay", type=float, default=None, help="Adam weight decay (default: TrainConfig)")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout before the output layer (default 0)")
    ap.add_argument("--patience", type=int, default=None, help="early-stopping patience (default: TrainConfig)")
    ap.add_argument("--tag", default="", help="suffix for the JSON file name, e.g. _drop03, so runs do not overwrite each other")
    args = ap.parse_args()
    cfg = T.TrainConfig()
    for field, value in (
        ("epochs", args.epochs), ("lr", args.lr), ("weight_decay", args.weight_decay), ("patience", args.patience)
    ):
        if value is not None:
            cfg = dataclasses.replace(cfg, **{field: value})
    if args.quick:
        main(n_seeds=1, tcfg=dataclasses.replace(cfg, epochs=2), dropout=args.dropout, tag=args.tag)
    else:
        main(n_seeds=args.seeds, tcfg=cfg, dropout=args.dropout, tag=args.tag)
