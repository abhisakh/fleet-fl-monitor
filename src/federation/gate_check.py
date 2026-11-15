"""Step 1 of the poisoning-versus-benign-update check: how often would a NAIVE "trial aggregation" gate
block a node in CLEAN runs?

The gate under test (the owner's idea, design.md refinement k): before a round's update is merged,
compare the aggregate WITH node j and the aggregate WITHOUT node j on validation windows, and block
j if leaving it out is better. In clean runs every block is a false block, so the rate printed here
is the false-block rate of that logic today. No new training: it reads the per-round diagnostics
already stored by `run_fedavg --diagnostics` (`full_val_rmse` and `loo_val_rmse`, validation windows
only, never test engines) for the four-subset run and for the IID-clients run.

Three versions of "leaving j out is better" (effect = RMSE without j minus RMSE with all; negative
means leaving j out is better; margin in cycles):
  overall      pooled validation RMSE over ALL nodes' windows (j's own windows included);
  others       the same over the windows of the other nodes only (j's own benefit removed);
  all_others   every other node is better without j by more than the margin ("degrades all nodes").

Limits: one-round effects, validation data of all nodes is treated as trusted (a poisoned node could
fake its own numbers), rounds before --min-round are left out (the first rounds are dominated by
the random start). A low false-block rate on clean runs does not show that poison is caught; that is
the next step (the separability study).

Run:  PYTHONPATH=src python -m federation.gate_check
Prints numbers only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.run_cnn import DEFAULT_OUT
from federation.analysis import _fmt, _rounds

DEFAULT_FILES = {
    "four NASA subsets (run Fdiag)": DEFAULT_OUT / "fedavg_3seeds_Fdiag.json",
    "IID clients (run iid)": DEFAULT_OUT / "fedavg_iid_3seeds_iid.json",
}
RULES = ("overall", "others", "all_others")


def pooled_rmse(rmse: dict, n: dict, nodes: list[str]) -> float:
    """RMSE over the validation windows of several nodes together (squared errors weighted by window count)."""
    w = np.array([n[k] for k in nodes], dtype=float)
    r = np.array([rmse[k] for k in nodes], dtype=float)
    return float(np.sqrt((w * r**2).sum() / w.sum()))


def val_counts(run: dict) -> dict[str, int]:
    """Number of validation windows per node (stored with the evaluation of the selected model)."""
    return {k: int(v["val"]["n"]) for k, v in run["on"].items()}


def cell_effects(run: dict, min_round: int = 3, seed: int = 0) -> list[dict]:
    """One entry per (round, node): the effect of leaving that node out of the round's average.

    overall / others: pooled RMSE without the node minus with all nodes (negative = leaving it out is
    better); worst_other: the largest per-node change among the OTHER nodes (negative = every other
    node is better without it)."""
    names = run["participants"]
    n = val_counts(run)
    out = []
    for d in _rounds(run, min_round):
        full = d["full_val_rmse"]
        for j in names:
            loo = d["clients"][j]["loo_val_rmse"]
            others = [k for k in names if k != j]
            out.append({
                "seed": seed,
                "round": d["round"],
                "node": j,
                "overall": pooled_rmse(loo, n, names) - pooled_rmse(full, n, names),
                "others": pooled_rmse(loo, n, others) - pooled_rmse(full, n, others),
                "worst_other": max(loo[k] - full[k] for k in others),
            })
    return out


def blocks(cell: dict, rule: str, margin: float) -> bool:
    """Would the gate block this node in this round?"""
    key = {"overall": "overall", "others": "others", "all_others": "worst_other"}[rule]
    return cell[key] < -margin


def all_cells(runs: list[dict], min_round: int = 3) -> list[dict]:
    return [c for s, r in enumerate(runs) for c in cell_effects(r, min_round, seed=s)]


def false_block_table(runs: list[dict], min_round: int = 3, margins=(0.0, 0.05, 0.1, 0.2)) -> pd.DataFrame:
    """Share of (seed, round) cells in which the gate blocks each node, per rule and margin;
    any_node = share of (seed, round) cells in which at least one node is blocked."""
    names = runs[0]["participants"]
    cells = all_cells(runs, min_round)
    rows = []
    for rule in RULES:
        for m in margins:
            row = {"rule": rule, "margin": m}
            for name in names:
                row[name] = round(float(np.mean([blocks(c, rule, m) for c in cells if c["node"] == name])), 2)
            per_cell: dict[tuple, list[bool]] = {}
            for c in cells:
                per_cell.setdefault((c["seed"], c["round"]), []).append(blocks(c, rule, m))
            row["any_node"] = round(float(np.mean([any(v) for v in per_cell.values()])), 2)
            rows.append(row)
    return pd.DataFrame(rows)


def mean_effect_table(runs: list[dict], min_round: int = 3) -> pd.DataFrame:
    """Per node: mean effect of leaving it out (cycles; negative = better without it), mean ± std over
    seeds of the per-seed mean over rounds."""
    names = runs[0]["participants"]
    cells = all_cells(runs, min_round)
    seeds = sorted({c["seed"] for c in cells})
    rows = []
    for name in names:
        row = {"node": name}
        for key in ("overall", "others"):
            per_seed = [np.mean([c[key] for c in cells if c["node"] == name and c["seed"] == s]) for s in seeds]
            row[key] = _fmt(per_seed, 2, signed=True)
        rows.append(row)
    return pd.DataFrame(rows)


def per_round_table(runs: list[dict], rule: str = "overall", margin: float = 0.0) -> pd.DataFrame:
    """For every round and node: number of seeds in which the gate blocks / number of seeds that ran the round."""
    names = runs[0]["participants"]
    cells = all_cells(runs, min_round=1)
    rounds = sorted({c["round"] for c in cells})
    data = {}
    for name in names:
        col = {}
        for r in rounds:
            sel = [c for c in cells if c["node"] == name and c["round"] == r]
            col[r] = f"{sum(blocks(c, rule, margin) for c in sel)}/{len(sel)}"
        data[name] = col
    return pd.DataFrame(data).rename_axis("round")


def main(files: dict[str, Path] | None = None, min_round: int = 3, margins=(0.0, 0.05, 0.1, 0.2)) -> None:
    print("# Naive trial-aggregation gate on CLEAN runs (numbers only)\n")
    print(f"effect = validation RMSE of the aggregate without the node minus the full aggregate (cycles); the gate blocks a "
          f"node when the effect is below minus the margin; rounds {min_round} and later for the tables, all rounds in the "
          f"per-round tables; every block here is a FALSE block (no fault was injected).\n")
    for label, path in (files or DEFAULT_FILES).items():
        path = Path(path)
        if not path.is_file():
            print(f"## {label}: {path.name} not found, skipped\n")
            continue
        runs = json.loads(path.read_text())["runs"]
        if "diagnostics" not in runs[0]:
            print(f"## {label}: {path.name} has no diagnostics, skipped\n")
            continue
        cells = all_cells(runs, min_round)
        print(f"## {label}: {len(runs)} seeds, {len(cells) // len(runs[0]['participants'])} (seed, round) cells, "
              f"{path.name}\n")
        print("Mean effect of leaving the node out (negative = better without it), mean ± std over seeds:\n")
        print(mean_effect_table(runs, min_round).to_string(index=False))
        print("\nShare of (seed, round) cells in which the gate blocks the node (false-block rate):\n")
        print(false_block_table(runs, min_round, margins).to_string(index=False))
        for rule in ("overall", "others"):
            print(f"\nBlocks per round, rule {rule}, margin 0 (seeds that block / seeds that ran the round):\n")
            print(per_round_table(runs, rule, 0.0).to_string())
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-round", type=int, default=3)
    ap.add_argument("--margins", default="0,0.05,0.1,0.2", help="comma-separated margins in cycles")
    ap.add_argument("--four", default=None, help="JSON of the four-subset run made with --diagnostics")
    ap.add_argument("--iid", default=None, help="JSON of the IID-clients run")
    a = ap.parse_args()
    files = dict(DEFAULT_FILES)
    keys = list(files)
    if a.four:
        files[keys[0]] = Path(a.four)
    if a.iid:
        files[keys[1]] = Path(a.iid)
    main(files, a.min_round, tuple(float(x) for x in a.margins.split(",")))
