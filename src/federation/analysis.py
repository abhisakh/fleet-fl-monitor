"""Tables from the per-round diagnostics of `fedavg.run_fedavg(..., diagnostics=True)`.

Everything here uses VALIDATION data only (never test engines) and describes one-round
effects: what a round's update looked like and what the global model would have scored
without a given client in that round's average. The first rounds are dominated by the
random initial model, so rounds before `min_round` are left out by default (a choice of this
analysis; the value is printed with the tables).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rounds(run: dict, min_round: int) -> list[dict]:
    if "diagnostics" not in run:
        raise ValueError("this run has no diagnostics; run it with diagnostics=True")
    kept = [d for d in run["diagnostics"] if d["round"] >= min_round]
    return kept or list(run["diagnostics"])  # a very short run falls back to all of its rounds


def _fmt(values, digits: int = 2, signed: bool = False) -> str:
    v = np.asarray(values, dtype=float)
    mean = f"{v.mean():+.{digits}f}" if signed else f"{v.mean():.{digits}f}"
    return f"{mean} ± {v.std(ddof=0):.{digits}f}"


def _per_seed_mean(runs: list[dict], min_round: int, getter) -> list[float]:
    """For each run (seed): the mean over its rounds of getter(round_dict)."""
    return [float(np.mean([getter(d) for d in _rounds(r, min_round)])) for r in runs]


def client_table(runs: list[dict], min_round: int = 3) -> pd.DataFrame:
    """Per client: share of the average (training windows), size of its update, and how well its
    update points the same way as the average update. Mean ± std over seeds of the per-seed
    mean over rounds."""
    rows = []
    for name in runs[0]["participants"]:
        rows.append(
            {
                "node": name,
                "weight": _fmt(_per_seed_mean(runs, min_round, lambda d: d["clients"][name]["weight"]), 3),
                "update_norm": _fmt(_per_seed_mean(runs, min_round, lambda d: d["clients"][name]["update_norm"]), 3),
                "cos_to_mean_update": _fmt(
                    _per_seed_mean(runs, min_round, lambda d: d["clients"][name]["cos_to_mean"]), 3
                ),
            }
        )
    return pd.DataFrame(rows)


def cosine_matrix(runs: list[dict], min_round: int = 3) -> pd.DataFrame:
    """Cosine similarity between the updates of two clients (row i, column j), mean over rounds and seeds."""
    names = runs[0]["participants"]
    data = {}
    for i in names:
        data[i] = {}
        for j in names:
            if i == j:
                data[i][j] = float("nan")
            else:
                v = _per_seed_mean(runs, min_round, lambda d: d["clients"][i]["cos_to_others"][j])
                data[i][j] = round(float(np.mean(v)), 3)
    return pd.DataFrame(data).T[names]


def influence_table(runs: list[dict], min_round: int = 3) -> pd.DataFrame:
    """One-round counterfactual influence, validation RMSE in cycles.

    Entry (without j, k) = RMSE on node k's validation windows of the aggregate WITHOUT client j,
    minus RMSE of the full aggregate. Positive: leaving j out makes node k worse (j was helping k).
    Negative: leaving j out makes node k better (j was hurting k). Mean ± std over seeds of the
    per-seed mean over rounds. The diagonal is the effect of leaving a node out for itself.
    """
    names = runs[0]["participants"]
    if len(names) < 2:
        raise ValueError("need at least two participating nodes")
    data = {}
    for j in names:
        data[f"without {j}"] = {
            k: _fmt(
                _per_seed_mean(
                    runs, min_round, lambda d: d["clients"][j]["loo_val_rmse"][k] - d["full_val_rmse"][k]
                ),
                2,
                signed=True,
            )
            for k in names
        }
    return pd.DataFrame(data).T[names]
