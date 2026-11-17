"""Gate 1 readiness check: false-flag rate on CLEAN engines and detection of INJECTED faults (numbers only).

For each node and several engine splits (more engines are scored out of sample):
  1. extract the raw per-cycle table (calibration engines = training engines of the split,
     score engines = its validation engines);
  2. calibrate Gate 1 on the clean calibration engines only, twice: v1 (only the R4 regression is
     cross-fitted) and v2 (all statistics cross-fitted, design.md refinement u);
  3. score the clean score engines (false flags) and, for each fault family and strength, copies of
     the score engines with faults injected into a share of them (detection).
Printed per gate version: false-flag rate with a 95 percent Wilson interval, share of injected engines
flagged hard and flagged hard or review for every fault and strength, and the minimum detectable
strength (MDS: smallest strength with at least 90 percent hard flags) for the swept families.
Gross families (stuck, jump, out_of_range, label) are the ones rules R1, R2, R3, R7 were written for;
held-out families (offset_step, gain_error) are in-range changes the rules were not written for.
The injected faults are synthetic and chosen by us: this shows how the gate behaves on them, not on
real vehicles. The default splits (seeds 5 to 9) are NEW: v1 was first evaluated on splits 0 to 4
(design.md section 11), v2 was designed after seeing those. Injection volume and strengths are fixed
(design.md refinement o) and are not changed here.

Run:  PYTHONPATH=src python -m monitor.gate1_check [--first-split 5] [--splits 5] [--share 0.3] [--subsets FD001 FD002] [--raw DIR]
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from pathlib import Path

import pandas as pd

from faults import engine_faults as ef
from loader import cmapss
from loader.extract import extract_node
from loader.prep import PrepConfig
from monitor.node_gate import GateConfig, fit_gate, flag_engines

SENSORS = list(PrepConfig().features)
GATES = {
    "v1": dataclasses.replace(GateConfig(), crossfit_all=False),
    "v2": GateConfig(),
    "v1c": dataclasses.replace(GateConfig(), crossfit_all=False, threshold="conformal"),
}
MDS_LEVEL = 0.9


def specs(share: float) -> list[tuple[str, float, str, object]]:
    """(family, strength, kind, injector); kind is 'gross' (rules written for it) or 'held-out'.
    Strengths: jump, out_of_range, offset_step in per-condition standard deviations; gain_error is the
    factor; stuck is the point in life where the sensor freezes; label faults in cycles."""
    s = SENSORS
    return [
        ("stuck", 0.5, "gross", ef.stuck(s, share, 0.5)),
        ("jump", 5.0, "gross", ef.jump(s, share, 5.0)),
        ("jump", 8.0, "gross", ef.jump(s, share, 8.0)),
        ("jump", 12.0, "gross", ef.jump(s, share, 12.0)),
        ("out_of_range", 6.0, "gross", ef.out_of_range(s, share, 6.0, 15)),
        ("out_of_range", 12.0, "gross", ef.out_of_range(s, share, 12.0, 15)),
        ("label_shift", 5.0, "gross", ef.label_noise(share, 5.0, "shift")),
        ("label_noise", 5.0, "gross", ef.label_noise(share, 5.0, "noise")),
        ("offset_step", 1.0, "held-out", ef.offset_step(s, share, 1.0)),
        ("offset_step", 2.0, "held-out", ef.offset_step(s, share, 2.0)),
        ("offset_step", 4.0, "held-out", ef.offset_step(s, share, 4.0)),
        ("gain_error", 1.1, "held-out", ef.gain_error(s, share, 1.1)),
        ("gain_error", 1.3, "held-out", ef.gain_error(s, share, 1.3)),
        ("gain_error", 1.6, "held-out", ef.gain_error(s, share, 1.6)),
    ]


# ------------------------------------------------------------------ statistics helpers
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 percent Wilson score interval for a share k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def minimum_detectable_strength(strengths, rates, level: float = MDS_LEVEL):
    """Smallest strength whose hard-flag rate is at least `level`; None if no strength reaches it."""
    ok = [float(s) for s, r in zip(strengths, rates) if r >= level]
    return min(ok) if ok else None


def false_flag_summary(flags: pd.DataFrame) -> dict:
    """Clean engines: how many were flagged hard (with a 95 percent interval), review share, distinct engines."""
    n = len(flags)
    k = int((flags["flag"] == "hard").sum())
    lo, hi = wilson_interval(k, n)
    return {
        "engines": n,
        "hard": k,
        "hard_rate": round(k / n, 3) if n else float("nan"),
        "ci95_low": round(lo, 3),
        "ci95_high": round(hi, 3),
        "review_rate": round(float((flags["flag"] == "review").mean()), 3) if n else float("nan"),
        "distinct_hard": int(flags.loc[flags["flag"] == "hard", "unit"].nunique()),
    }


def mds_table(hard: pd.DataFrame) -> pd.DataFrame:
    """`hard`: rows (kind, family, strength), columns nodes, values = hard-flag rate. Returns one row per
    swept family (at least two strengths), columns nodes, value = MDS (NaN when no strength reaches the level)."""
    out = {}
    for (_, family), g in hard.groupby(level=["kind", "family"]):
        if len(g) < 2:
            continue
        strengths = g.index.get_level_values("strength")
        out[family] = {c: minimum_detectable_strength(strengths, g[c].to_numpy()) for c in g.columns}
    return pd.DataFrame(out).T


# ------------------------------------------------------------------ main
def main(subsets=cmapss.SUBSETS, first_split: int = 5, n_splits: int = 5, share: float = 0.3,
         raw_dir: Path | None = None, extract=extract_node) -> None:
    clean_rows, injected_rows = [], []
    for subset in subsets:
        for split in range(first_split, first_split + n_splits):
            cfg = dataclasses.replace(PrepConfig(), seed=split)
            ex = extract(subset, cfg, raw_dir)
            models = {g: fit_gate(ex.clean, ex.calib_units, ex.features, gcfg) for g, gcfg in GATES.items()}
            for g, model in models.items():
                fl = flag_engines(model, ex.table, ex.score_units)
                fl.insert(0, "split", split)
                fl.insert(0, "subset", subset)
                fl.insert(0, "gate", g)
                clean_rows.append(fl)
            for family, strength, kind, injector in specs(share):
                exi = extract(subset, cfg, raw_dir, injector=injector, seed=split)
                for g, model in models.items():
                    fl = flag_engines(model, exi.table, exi.score_units)
                    inj = fl[fl["unit"].isin(exi.truth["unit"])].copy()
                    inj.insert(0, "strength", strength)
                    inj.insert(0, "family", family)
                    inj.insert(0, "kind", kind)
                    inj.insert(0, "subset", subset)
                    inj.insert(0, "gate", g)
                    injected_rows.append(inj)

    clean = pd.concat(clean_rows, ignore_index=True)
    inj = pd.concat(injected_rows, ignore_index=True)
    print("# Gate 1 readiness check, v1 against v2 (numbers only)\n")
    print(f"engine splits {first_split} to {first_split + n_splits - 1} per node; share of score engines injected: {share}; "
          f"budget {GATES['v2'].budget} (hard), {GATES['v2'].review_budget} (per review rule); "
          f"v1 = only the R4 regression cross-fitted, v2 = all statistics cross-fitted, v1c = v1 with conformal thresholds\n")

    print("## Clean engines flagged hard (per (engine, split) scoring; an engine can be scored in several splits)\n")
    rows = []
    for (g, subset), part in clean.groupby(["gate", "subset"]):
        rows.append({"gate": g, "subset": subset, **false_flag_summary(part)})
    print(pd.DataFrame(rows).to_string(index=False))

    inj["hard"] = inj["flag"] == "hard"
    inj["any"] = inj["flag"] != "ok"
    rate = inj.groupby(["gate", "kind", "family", "strength", "subset"])[["hard", "any"]].mean().round(2)
    for g in GATES:
        sub = rate.xs(g, level="gate")
        print(f"\n## Gate {g}: share of injected engines flagged HARD (rows: kind, family, strength; columns: node)\n")
        print(sub["hard"].unstack("subset").to_string())
        print(f"\n## Gate {g}: share flagged hard OR review\n")
        print(sub["any"].unstack("subset").to_string())
        print(f"\n## Gate {g}: minimum detectable strength (smallest strength with at least {MDS_LEVEL:.0%} hard flags; NaN = not reached)\n")
        print(mds_table(sub["hard"].unstack("subset")).to_string())

    print("\n## Clean engines flagged by gate v2 (subset, split, unit, flag, rules, sensors)\n")
    ff = clean[(clean["gate"] == "v2") & (clean["flag"] != "ok")]
    if ff.empty:
        print("none")
    else:
        print(ff[["subset", "split", "unit", "flag", "rules", "why"]].sort_values(["subset", "unit", "split"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first-split", type=int, default=5)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--subsets", nargs="*", default=list(cmapss.SUBSETS))
    ap.add_argument("--raw", type=Path, default=None)
    a = ap.parse_args()
    main(a.subsets, a.first_split, a.splits, a.share, a.raw)
