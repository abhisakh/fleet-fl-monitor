"""Monte Carlo check of the Gate 1 false-alarm math (design.md refinement x).

Question: under which noise assumptions does Gate 1 flag clean engines at the rate its thresholds promise?
Method: simulate CLEAN engines (two operating conditions, a shared health state that moves all sensors,
engine-specific degradation path, noise sigma = 1), calibrate Gate 1 on `n_cal` engines and score `n_score`
fresh clean engines, repeated `reps` times. Every flag is a false flag. Noise models:
  gaussian        independent Gaussian noise (the assumption behind the threshold math)
  student4        heavy tails: Student t with 4 degrees of freedom, scaled to unit variance
  quantised_half  4 of 14 sensors rounded to a grid of 0.5 sigma (like integer-valued sensors)
  quantised_one   the same with a grid of 1.0 sigma (coarse)
  engine_scale    every engine has its own noise level, sigma_e = exp(0.25 * N(0, 1))
  shocks          Gaussian noise plus, in 4 percent of the engines, one cycle in which 4 sensors jump by 6 sigma together
Promised (hypotheses written here BEFORE the first run): R1 and R3 about 1 percent each (budget 2 percent
split over the two, R1 lower because of the 2 percent floor), R2 about 0 on continuous noise, hard total
about 2 to 3 percent on gaussian; student4 and engine_scale inflate R1 and R3; quantised noise inflates R2;
shocks inflate R3 by about the shock rate.
Observed (2026-11-13, design.md section 11): with 80 calibration engines the plain quantile flags 6.4 percent
of clean Gaussian engines hard, not 2; heavy tails and engine-specific noise did NOT inflate R1 and R3 (the
empirical thresholds adapt); quantised noise inflated R2; the conformal threshold roughly halves the rate.
These are simulated engines: the table says which assumption breaks the false-alarm control, not what the
real C-MAPSS false-flag rate is.

Run:  PYTHONPATH=src python -m monitor.mc_false_alarm [--n-cal 80] [--n-score 400] [--reps 5] [--thresholds quantile conformal]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from loader.extract import extract_from_table
from loader.prep import PrepConfig
from monitor.gate1_check import wilson_interval
from monitor.node_gate import GateConfig, fit_gate, flag_engines

SENS = list(PrepConfig().features)
NOISE_MODELS = ("gaussian", "student4", "quantised_half", "quantised_one", "engine_scale", "shocks")


def simulate_table(n_units: int, noise: str, rng: np.random.Generator) -> pd.DataFrame:
    """Raw-looking C-MAPSS table of clean engines under one noise model."""
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}")
    k = len(SENS)
    slope = np.linspace(1.0, 3.0, k)  # how strongly each sensor follows the health state
    frames = []
    for u in range(1, n_units + 1):
        t = int(rng.integers(130, 300))
        cyc = np.arange(1, t + 1)
        cond = rng.integers(0, 2, size=t)
        h = (cyc / t) ** 2 * rng.uniform(0.7, 1.3)
        sigma = np.exp(0.25 * rng.normal()) if noise == "engine_scale" else 1.0
        eps = rng.standard_t(4, size=(t, k)) / np.sqrt(2.0) if noise == "student4" else rng.normal(size=(t, k))
        x = 5.0 * np.arange(k) + 7.0 * cond[:, None] + 2.0 * h[:, None] * slope[None, :] + sigma * eps
        if noise.startswith("quantised"):
            step = 0.5 if noise == "quantised_half" else 1.0
            x[:, :4] = np.round(x[:, :4] / step) * step
        if noise == "shocks" and rng.random() < 0.04:
            t0 = int(rng.integers(5, t - 5))
            idx = rng.choice(k, size=4, replace=False)
            x[t0, idx] += rng.choice([-1.0, 1.0], size=4) * 6.0
        d = {"unit": u, "cycle": cyc,
             "setting_1": 10.0 * cond + rng.normal(0, 0.01, t),
             "setting_2": 0.25 * cond + rng.normal(0, 0.0005, t),
             "setting_3": 100.0 + rng.normal(0, 0.01, t)}
        d.update({s: x[:, j] for j, s in enumerate(SENS)})
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True)


def mc_flags(noise: str, n_cal: int = 80, n_score: int = 400, reps: int = 5, seed: int = 0,
             gate_cfg: GateConfig | None = None) -> pd.DataFrame:
    """Flags of the clean score engines over all replicates (every flag is a false flag)."""
    gate_cfg = gate_cfg or GateConfig(crossfit_all=False)
    out = []
    for rep in range(reps):
        rng = np.random.default_rng([seed, rep])
        table = simulate_table(n_cal + n_score, noise, rng)
        cfg = PrepConfig(val_fraction=n_score / (n_cal + n_score), seed=int(rng.integers(1_000_000)))
        ex = extract_from_table("MC", table, cfg)
        model = fit_gate(ex.clean, ex.calib_units, ex.features, gate_cfg)
        fl = flag_engines(model, ex.table, ex.score_units)
        fl.insert(0, "rep", rep)
        out.append(fl)
    return pd.concat(out, ignore_index=True)


def summarize(flags: pd.DataFrame) -> dict:
    n = len(flags)
    k = int((flags["flag"] == "hard").sum())
    lo, hi = wilson_interval(k, n)
    out = {"engines": n, "hard": round(k / n, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
           "R1": round(float(flags["R1"].mean()), 3), "R2": round(float(flags["R2"].mean()), 3),
           "R3": round(float(flags["R3"].mean()), 3), "review": round(float((flags["flag"] == "review").mean()), 3)}
    if "rep" in flags.columns:  # hard-flag rate of each replicate (each has its own calibration)
        per_rep = flags.groupby("rep")["flag"].apply(lambda f: float((f == "hard").mean()))
        out["rep_min"], out["rep_max"] = round(float(per_rep.min()), 3), round(float(per_rep.max()), 3)
    return out


def main(n_cal: int = 80, n_score: int = 400, reps: int = 5, seed: int = 0, models=NOISE_MODELS,
         thresholds=("quantile", "conformal"), crossfit_all: bool = False) -> pd.DataFrame:
    rows = []
    for thr in thresholds:
        cfg = GateConfig(crossfit_all=crossfit_all, threshold=thr)
        for m in models:
            rows.append({"threshold": thr, "noise": m, **summarize(mc_flags(m, n_cal, n_score, reps, seed, cfg))})
    table = pd.DataFrame(rows)
    print("# Monte Carlo false-alarm check of Gate 1 on simulated clean engines (numbers only)\n")
    print(f"{reps} replicates, {n_cal} calibration and {n_score} scored clean engines each; "
          f"gate {'v2' if crossfit_all else 'v1'} (crossfit_all={crossfit_all}); "
          "threshold 'quantile' = plain empirical quantile, 'conformal' = the ceil((n+1)(1-alpha))-th smallest calibration score; "
          "every flag is a false flag; R1, R2, R3 = share of engines flagged by that rule; hard = R1 or R2 or R3; "
          "the 95 percent interval treats all scored engines as independent although they share only "
          f"{reps} calibrations, so rep_min and rep_max (hard rate of the single replicates) show the spread between calibrations\n")
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-cal", type=int, default=80)
    ap.add_argument("--n-score", type=int, default=400)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thresholds", nargs="*", default=["quantile", "conformal"], choices=["quantile", "conformal"])
    ap.add_argument("--crossfit-all", action="store_true", help="gate v2: every statistic cross-fitted (default: v1)")
    a = ap.parse_args()
    main(a.n_cal, a.n_score, a.reps, a.seed, thresholds=tuple(a.thresholds), crossfit_all=a.crossfit_all)
