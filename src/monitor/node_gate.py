"""Gate 1 (node, engine level): deterministic checks on the raw per-cycle data of each engine.

Rules (design.md refinement q; starting points, thresholds come from a false-flag budget on clean
CALIBRATION engines, never from injected faults):
  HARD (engine is held out of local training and reported):
    R1 envelope     share of cycles outside the per-condition range of the calibration engines
    R2 stuck        a raw value repeated for at least `stuck_len` consecutive cycles
    R3 jump         largest cycle-to-cycle change (robust z-units) far above the calibration engines
    R7 label        RUL does not fall by exactly 1 per cycle, or is not 0 at the last cycle (C-MAPSS only)
  REVIEW (engine is held for a human, not deleted):
    R4 consistency  a sensor disagrees with the others (per-condition linear prediction)
    R5 early level  early-life level far from the node's other engines
    R6 trend        a sensor that rises toward failure in every calibration engine is flat or falling

Robust statistics (median and MAD) are taken per operating condition. Thresholds: for each data-driven
rule the engine score on clean calibration engines is compared with its own sensor scale (95 percent
quantile) and the threshold is the quantile of the engine scores at 1 - budget; the hard budget is
split over R1 and R3, the review budget applies to each review rule. R2 needs no budget (the length
is above the longest natural run), R6 uses the calibration minimum minus a slack.

Cross-fitting (`GateConfig.crossfit_all`, design.md refinement u): the calibration engines are split into
engine folds; the scores of the engines of one fold are computed with statistics (median, MAD, envelope,
regression) fitted on the OTHER folds, and the thresholds are set on these out-of-fold scores. Without
it (v1) the statistics come from all calibration engines, the same engines that set the thresholds, so
the thresholds are optimistic for new engines; only the R4 regression was cross-fitted in v1.

Threshold rule (`GateConfig.threshold`): "quantile" is the plain empirical quantile of the calibration scores;
"conformal" takes the ceil((n+1)(1-alpha))-th smallest score (split-conformal order statistic, capped at
the maximum). With few calibration engines the plain quantile is too low: in simulation with 80 clean
Gaussian engines it flags about 6 percent hard instead of about 2 (design.md section 11).

What Gate 1 says: this engine's data disagrees with the node's own history or with the physics.
It cannot tell a malicious node from a faulty sensor; a consistent shift of all sensors with matching
labels would pass it. The label rule is specific to C-MAPSS. Calibration engines must be clean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from loader.explore import ks_statistic

HARD_RULES = ("R1", "R2", "R3", "R7")
REVIEW_RULES = ("R4", "R5", "R6")
RULES = HARD_RULES + REVIEW_RULES


@dataclass(frozen=True)
class GateConfig:
    budget: float = 0.02  # false-flag budget on clean engines for the hard data-driven rules together (R1, R3)
    review_budget: float = 0.02  # per review rule (R4, R5)
    min_stuck: int = 5  # shortest repeated-value run that can count as stuck
    min_out_frac: float = 0.02  # R1 never flags below this share of cycles outside the envelope
    early_cycles: int = 30  # early life for R5 and R6
    trend_sensors: tuple = ("sensor_2", "sensor_3", "sensor_4", "sensor_11", "sensor_17")
    trend_slack: float = 0.5  # R6 bound = calibration minimum minus slack * std of the calibration trends
    mad_scale: float = 1.4826
    q_lo: float = 0.001
    q_hi: float = 0.999
    folds: int = 5  # engine folds for the cross-fitted calibration scores
    crossfit_all: bool = True  # True: all statistics cross-fitted (v2); False: only the R4 regression (v1)
    threshold: str = "quantile"  # "quantile": empirical quantile of the calibration scores; "conformal": see module docstring
    ridge: float = 1e-6


@dataclass
class GateModel:
    sensors: list
    cfg: GateConfig
    median: np.ndarray  # (conditions, sensors)
    scale: np.ndarray  # robust spread (MAD * 1.4826), same shape
    lo: np.ndarray  # envelope
    hi: np.ndarray
    reg: dict  # condition -> (sensors, sensors) regression coefficients (last column = intercept)
    trend_idx: list
    stuck_len: np.ndarray = None
    scale3: np.ndarray = None
    scale4: np.ndarray = None
    scale5: np.ndarray = None
    thr1: float = 0.0
    thr3: float = 0.0
    thr4: float = 0.0
    thr5: float = 0.0
    trend_bound: np.ndarray = None
    cal_early_z: np.ndarray = field(default=None, repr=False)  # early-life z of calibration engines (drift summaries)


# ------------------------------------------------------------------ small numeric helpers
def longest_equal_run(x: np.ndarray) -> np.ndarray:
    """(T, K) -> longest run of equal consecutive values per column (at least 1)."""
    t, k = x.shape
    best = np.ones(k, dtype=int)
    run = np.ones(k, dtype=int)
    for i in range(1, t):
        run = np.where(x[i] == x[i - 1], run + 1, 1)
        best = np.maximum(best, run)
    return best


def _fit_one(z: np.ndarray, ridge: float) -> np.ndarray:
    """Per sensor k: least squares of z[:, k] on the other sensors plus an intercept. Returns (K, K)."""
    n, k = z.shape
    ones = np.ones((n, 1))
    coefs = np.zeros((k, k))
    reg = ridge * np.eye(k)
    reg[-1, -1] = 0.0  # no ridge on the intercept
    for j in range(k):
        a = np.hstack([np.delete(z, j, axis=1), ones])
        coefs[j] = np.linalg.solve(a.T @ a + reg, a.T @ z[:, j])
    return coefs


def _predict_one(coefs: np.ndarray, z: np.ndarray) -> np.ndarray:
    n, k = z.shape
    ones = np.ones((n, 1))
    out = np.empty((n, k))
    for j in range(k):
        out[:, j] = np.hstack([np.delete(z, j, axis=1), ones]) @ coefs[j]
    return out


def _fit_regressions(z: np.ndarray, cond: np.ndarray, ridge: float) -> dict:
    k = z.shape[1]
    reg = {}
    for c in np.unique(cond):
        zc = z[cond == c]
        if len(zc) >= 10 * k:
            reg[int(c)] = _fit_one(zc, ridge)
    return reg


def _r4_score(reg: dict, z: np.ndarray, cond: np.ndarray) -> np.ndarray:
    """Mean absolute residual per sensor of the cross-sensor prediction over the engine's cycles."""
    pred = z.copy()  # conditions without a regression give residual 0
    for c in np.unique(cond):
        r = reg.get(int(c))
        if r is not None:
            m = cond == c
            pred[m] = _predict_one(r, z[m])
    return np.abs(z - pred).mean(axis=0)


def _engine_arrays(table: pd.DataFrame, units, sensors: list) -> dict:
    """unit -> (raw values (T, K), condition ids (T,), RUL labels (T,) or None), in cycle order."""
    sub = table[table["unit"].isin(np.asarray(units))]
    has_rul = "rul" in sub.columns
    out = {}
    for u, g in sub.groupby("unit", sort=True):
        g = g.sort_values("cycle")
        out[int(u)] = (
            g[sensors].to_numpy(dtype=float),
            g["condition"].to_numpy(dtype=int),
            g["rul"].to_numpy() if has_rul else None,
        )
    return out


def _fit_all(engines: list, n_cond: int, k: int, cfg: GateConfig) -> tuple:
    """Statistics of a set of engines: median, scale, envelope (lo, hi) per condition and sensor, regressions."""
    x_all = np.concatenate([e[0] for e in engines])
    c_all = np.concatenate([e[1] for e in engines])
    median, scale = np.zeros((n_cond, k)), np.ones((n_cond, k))
    lo, hi = np.zeros((n_cond, k)), np.zeros((n_cond, k))
    for c in range(n_cond):
        xc = x_all[c_all == c]
        if len(xc) < 10 * k:
            raise ValueError(f"condition {c} has only {len(xc)} calibration rows")
        med = np.median(xc, axis=0)
        mad = np.median(np.abs(xc - med), axis=0) * cfg.mad_scale
        sd = xc.std(axis=0)
        median[c], scale[c] = med, np.where(mad > 1e-12, mad, np.where(sd > 1e-12, sd, 1.0))
        lo[c], hi[c] = np.quantile(xc, cfg.q_lo, axis=0), np.quantile(xc, cfg.q_hi, axis=0)
    z_all = (x_all - median[c_all]) / scale[c_all]
    return median, scale, lo, hi, _fit_regressions(z_all, c_all, cfg.ridge)


def _raw_scores(model: GateModel, x: np.ndarray, cond: np.ndarray, reg: dict | None = None) -> dict:
    n, t = model.cfg.early_cycles, len(x)
    z = (x - model.median[cond]) / model.scale[cond]
    out = {
        "f1": ((x < model.lo[cond]) | (x > model.hi[cond])).mean(axis=0),
        "run": longest_equal_run(x),
        "d3": np.abs(np.diff(z, axis=0)).max(axis=0) if t >= 2 else np.zeros(x.shape[1]),
        "r4": _r4_score(model.reg if reg is None else reg, z, cond),
        "l5": None,
        "trend": None,
    }
    if t >= 2 * n:
        early = z[:n]
        out["l5"] = np.abs(early.mean(axis=0))
        out["trend"] = (z[-n:].mean(axis=0) - early.mean(axis=0))[model.trend_idx]
    return out


def _q(values: np.ndarray, p: float, default: float, method: str = "quantile") -> float:
    if not len(values):
        return default
    if method == "conformal":
        v = np.sort(np.asarray(values, dtype=float))
        return float(v[min(math.ceil((len(v) + 1) * p), len(v)) - 1])
    return float(np.quantile(values, p))


# ------------------------------------------------------------------ calibration
def fit_gate(table: pd.DataFrame, calib_units, sensors, cfg: GateConfig = GateConfig()) -> GateModel:
    """Calibrate Gate 1 on CLEAN calibration engines of one node (raw table from `loader.extract`)."""
    sensors = list(sensors)
    if cfg.threshold not in ("quantile", "conformal"):
        raise ValueError("threshold must be 'quantile' or 'conformal'")
    eng = _engine_arrays(table, calib_units, sensors)
    if len(eng) < 2 * cfg.folds:
        raise ValueError(f"need at least {2 * cfg.folds} calibration engines, got {len(eng)}")
    k = len(sensors)
    c_cat = np.concatenate([e[1] for e in eng.values()])
    if (c_cat < 0).any():
        raise ValueError("calibration rows with an unknown operating condition")
    n_cond = int(c_cat.max()) + 1
    median, scale, lo, hi, reg = _fit_all(list(eng.values()), n_cond, k, cfg)
    trend_idx = [i for i, s in enumerate(sensors) if s in cfg.trend_sensors]
    model = GateModel(sensors, cfg, median, scale, lo, hi, reg, trend_idx)

    # Out-of-fold scores of the calibration engines (the thresholds are set on these).
    units = sorted(eng)
    f1, run, d3, r4, l5, trend = [], [], [], [], [], []
    for f in range(cfg.folds):
        held = set(units[f :: cfg.folds])
        rest = [eng[u] for u in units if u not in held]
        if cfg.crossfit_all:
            fold_model = GateModel(sensors, cfg, *_fit_all(rest, n_cond, k, cfg), trend_idx)
            reg_f = fold_model.reg
        else:  # v1: statistics from all calibration engines, only the R4 regression is cross-fitted
            fold_model = model
            z_rest = np.concatenate([(e[0] - median[e[1]]) / scale[e[1]] for e in rest])
            reg_f = _fit_regressions(z_rest, np.concatenate([e[1] for e in rest]), cfg.ridge)
        for u in sorted(held):
            raw = _raw_scores(fold_model, eng[u][0], eng[u][1], reg=reg_f)
            f1.append(raw["f1"]); run.append(raw["run"]); d3.append(raw["d3"]); r4.append(raw["r4"])
            if raw["l5"] is not None:
                l5.append(raw["l5"]); trend.append(raw["trend"])
    f1, run, d3, r4 = (np.array(a) for a in (f1, run, d3, r4))

    model.stuck_len = np.maximum(cfg.min_stuck, run.max(axis=0) + 1)
    model.thr1 = max(_q(f1.max(axis=1), 1 - cfg.budget / 2, 0.0, cfg.threshold), cfg.min_out_frac)
    model.scale3 = np.maximum(np.quantile(d3, 0.95, axis=0), 1e-9)
    model.thr3 = _q((d3 / model.scale3).max(axis=1), 1 - cfg.budget / 2, np.inf, cfg.threshold)
    model.scale4 = np.maximum(np.quantile(r4, 0.95, axis=0), 1e-9)
    model.thr4 = _q((r4 / model.scale4).max(axis=1), 1 - cfg.review_budget, np.inf, cfg.threshold)
    n = cfg.early_cycles
    if l5:
        l5 = np.array(l5)
        model.scale5 = np.maximum(np.quantile(l5, 0.95, axis=0), 1e-9)
        model.thr5 = _q((l5 / model.scale5).max(axis=1), 1 - cfg.review_budget, np.inf, cfg.threshold)
        trend = np.array(trend)
        model.trend_bound = (trend.min(axis=0) - cfg.trend_slack * trend.std(axis=0)) if trend.shape[1] else np.zeros(0)
        model.cal_early_z = np.concatenate(
            [((x - median[c]) / scale[c])[:n] for x, c, _ in eng.values() if len(x) >= 2 * n]
        )
    else:
        model.scale5 = np.ones(k)
        model.thr5 = np.inf
        model.trend_bound = np.full(len(trend_idx), -np.inf)
        model.cal_early_z = np.zeros((0, k))
    return model


# ------------------------------------------------------------------ scoring
def score_engine(model: GateModel, x: np.ndarray, cond: np.ndarray, rul=None) -> tuple[dict, bool]:
    """Triggered sensors per rule (boolean arrays over sensors) and the label rule R7."""
    raw = _raw_scores(model, x, cond)
    k = len(model.sensors)
    trig = {
        "R1": raw["f1"] > model.thr1,
        "R2": raw["run"] >= model.stuck_len,
        "R3": raw["d3"] / model.scale3 > model.thr3,
        "R4": raw["r4"] / model.scale4 > model.thr4,
        "R5": (raw["l5"] / model.scale5 > model.thr5) if raw["l5"] is not None else np.zeros(k, dtype=bool),
    }
    r6 = np.zeros(k, dtype=bool)
    if raw["trend"] is not None and len(model.trend_idx):
        r6[model.trend_idx] = raw["trend"] < model.trend_bound
    trig["R6"] = r6
    r7 = False
    if rul is not None and len(rul):
        rul = np.asarray(rul)
        r7 = bool((np.diff(rul) != -1).sum() + (rul[-1] != 0) > 0)
    return trig, r7


def flag_engines(model: GateModel, table: pd.DataFrame, units) -> pd.DataFrame:
    """One row per engine: flag ('hard', 'review' or 'ok'), the rules and sensors that fired, booleans per rule."""
    rows = []
    for u, (x, cond, rul) in _engine_arrays(table, units, model.sensors).items():
        trig, r7 = score_engine(model, x, cond, rul)
        fired = {r: bool(trig[r].any()) for r in ("R1", "R2", "R3", "R4", "R5", "R6")}
        fired["R7"] = r7
        why = [f"{r}:{','.join(s for s, hit in zip(model.sensors, trig[r]) if hit)}" for r in trig if fired[r]]
        if r7:
            why.append("R7:label")
        flag = "hard" if any(fired[r] for r in HARD_RULES) else ("review" if any(fired[r] for r in REVIEW_RULES) else "ok")
        rows.append({"unit": u, "n_cycles": len(x), "flag": flag,
                     "rules": ",".join(r for r in RULES if fired[r]), "why": "; ".join(why), **{r: fired[r] for r in RULES}})
    cols = ["unit", "n_cycles", "flag", "rules", "why", *RULES]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ evaluation and reporting
def false_flag_rates(flags: pd.DataFrame, truth: pd.DataFrame | None = None) -> dict:
    """Share of CLEAN engines (not in `truth`) flagged hard or review, and the share per rule."""
    clean = flags if truth is None or truth.empty else flags[~flags["unit"].isin(truth["unit"])]
    n = len(clean)
    out = {"n": n, "hard": float((clean["flag"] == "hard").mean()) if n else float("nan"),
           "review": float((clean["flag"] == "review").mean()) if n else float("nan")}
    out.update({r: float(clean[r].mean()) if n else float("nan") for r in RULES})
    return out


def detection_table(flags: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Per injected family: engines, share flagged hard / review only / missed, and share per rule."""
    cols = ["family", "n", "hard", "review_only", "missed", *RULES]
    if truth is None or truth.empty:
        return pd.DataFrame(columns=cols)
    f = flags.set_index("unit")
    rows = []
    for fam, g in truth.groupby("family"):
        sub = f.loc[[u for u in g["unit"].unique() if u in f.index]]
        if sub.empty:
            continue
        rows.append({"family": fam, "n": len(sub), "hard": float((sub["flag"] == "hard").mean()),
                     "review_only": float((sub["flag"] == "review").mean()),
                     "missed": float((sub["flag"] == "ok").mean()), **{r: float(sub[r].mean()) for r in RULES}})
    return pd.DataFrame(rows, columns=cols)


def early_life_ks(model: GateModel, table: pd.DataFrame, units) -> pd.Series:
    """Drift summary a node can send to the server: KS statistic per sensor between the early life
    (z-scores) of the given engines and of the calibration engines (0 = same distribution)."""
    rows = []
    for x, cond, _ in _engine_arrays(table, units, model.sensors).values():
        if len(x) >= model.cfg.early_cycles:
            z = (x - model.median[cond]) / model.scale[cond]
            rows.append(z[: model.cfg.early_cycles])
    if not rows or not len(model.cal_early_z):
        return pd.Series(np.nan, index=model.sensors)
    new = np.concatenate(rows)
    return pd.Series([ks_statistic(model.cal_early_z[:, j], new[:, j]) for j in range(len(model.sensors))], index=model.sensors)


def node_report(flags: pd.DataFrame) -> dict:
    """What a node would send to the server about its engines: counts and reasons, never raw data."""
    return {
        "engines": int(len(flags)),
        "hard": int((flags["flag"] == "hard").sum()),
        "review": int((flags["flag"] == "review").sum()),
        "by_rule": {r: int(flags[r].sum()) for r in RULES},
    }
