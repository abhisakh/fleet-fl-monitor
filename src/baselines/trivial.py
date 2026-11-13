"""Sub-step 2a: the trivial baseline. Predict the same number for every sample: the mean RUL of
the node's training windows (on the capped scale). Any model has to beat this.

Run (after `python -m loader.prep` has written data/processed/):
    PYTHONPATH=src python -m baselines.trivial
Prints numbers only. NumPy and pandas only, no torch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from loader import cmapss
from loader.prep import DEFAULT_PROCESSED_DIR, NodeData, load_node
from models.metrics import summarize


def mean_rul_baseline(y_train: np.ndarray, targets: dict) -> dict:
    """Constant prediction = mean of y_train. `targets` maps a name to true RUL arrays.
    Returns {"constant": c, <name>: metrics dict, ...}."""
    c = float(np.mean(y_train))
    out = {"constant": c}
    for name, y in targets.items():
        out[name] = summarize(np.full(len(y), c), y)
    return out


def baseline_for_node(node: NodeData) -> dict:
    """Validation windows, test engines (labels capped at the training cap, the primary scale)
    and test engines on the raw scale (uncapped true RUL)."""
    res = mean_rul_baseline(
        node.y_train,
        {"val": node.y_val, "test": node.y_test, "test_raw": node.y_test_raw},
    )
    res["subset"] = node.subset
    return res


def table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append(
            {
                "subset": r["subset"],
                "constant": round(r["constant"], 1),
                "val_rmse": round(r["val"]["rmse"], 2),
                "test_rmse": round(r["test"]["rmse"], 2),
                "test_mae": round(r["test"]["mae"], 2),
                "test_score": round(r["test"]["score"], 1),
                "test_score_mean": round(r["test"]["score_mean"], 2),
                "test_raw_rmse": round(r["test_raw"]["rmse"], 2),
                "test_raw_score_mean": round(r["test_raw"]["score_mean"], 2),
                "n_val": r["val"]["n"],
                "n_test": r["test"]["n"],
            }
        )
    return pd.DataFrame(rows)


def main(processed_dir: Path | None = None) -> None:
    processed_dir = Path(processed_dir or DEFAULT_PROCESSED_DIR)
    results = [baseline_for_node(load_node(processed_dir / f"{s}.npz")) for s in cmapss.SUBSETS]
    print("# Trivial baseline: predict the training-mean RUL (numbers only)\n")
    print(table(results).to_string(index=False))
    print(
        "\nval = validation windows; test = last window of each test engine, true RUL capped at the "
        "training cap (primary scale); test_raw = same engines, uncapped true RUL. Score = NASA PHM08 "
        "score (sum), score_mean = per engine. Lower is better for every column."
    )


if __name__ == "__main__":
    main()
