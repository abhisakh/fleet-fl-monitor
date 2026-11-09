"""Read-only exploration of the C-MAPSS inputs: numbers and plots.

Run from the repo root (plots need matplotlib: pip install -e ".[analysis]"):
    PYTHONPATH=src python -m loader.explore
Outputs go to results/data_understanding/ (git-ignored): CSV tables and PNG plots.

This is NOT the final preprocessing. Labels, normalisation and windowing are built
in sub-steps 1c and 1d. The helpers here are exploratory, so that the choices
(feature set, normalisation, window length, RUL cap) can be made by looking at the data.
Nothing here modifies the raw files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import cmapss

RUL_CAP = 125  # common choice in the literature; the real cap is decided in sub-step 1c
EARLY_CYCLES = 30  # "healthy phase" used to compare train and test distributions
TREND_THRESHOLD = 0.5  # z-units: late-minus-early change above which an engine counts as rising or falling
HIST_SENSORS = ["sensor_7", "sensor_11", "sensor_12", "sensor_15", "sensor_20", "sensor_21"]
WINDOW_LENGTHS = (30, 80)
SAMPLE_ENGINES = 5  # engines overlaid in the degradation plots, so each line has a known unit
SENSORS = cmapss.SENSOR_COLS


# ----------------------------------------------------------------- operating conditions
def condition_key(df: pd.DataFrame) -> pd.Series:
    """Text key of the operating condition per row.

    Settings carry small noise, so they are rounded first, with the same rounding
    as loader.audit.operating_conditions (setting_1 and setting_3 to whole numbers,
    setting_2 to 2 decimals). Check the keys by eye.
    """
    s1 = (df["setting_1"].round(0) + 0.0).astype(str)
    s2 = (df["setting_2"].round(2) + 0.0).astype(str)
    s3 = (df["setting_3"].round(0) + 0.0).astype(str)
    return s1 + "|" + s2 + "|" + s3


def condition_ids(train: pd.DataFrame, other: pd.DataFrame | None = None):
    """Integer condition id per row, defined from the training table.

    Returns (train_ids, other_ids). Rows of `other` with a condition not seen in
    training get id -1.
    """
    train_key = condition_key(train)
    mapping = {k: i for i, k in enumerate(sorted(train_key.unique()))}
    train_ids = train_key.map(mapping).astype(int)
    if other is None:
        return train_ids, None
    other_ids = condition_key(other).map(mapping).fillna(-1).astype(int)
    return train_ids, other_ids


def regime_switch_rate(df: pd.DataFrame, cond: pd.Series) -> pd.Series:
    """Per engine: share of consecutive cycles where the operating condition changes."""
    d = pd.DataFrame({"unit": df["unit"], "cycle": df["cycle"], "cond": cond})
    d = d.sort_values(["unit", "cycle"])
    changed = d.groupby("unit")["cond"].diff().fillna(0).ne(0)
    n_changes = changed.groupby(d["unit"]).sum()
    n_steps = (d.groupby("unit").size() - 1).clip(lower=1)
    return (n_changes / n_steps).rename("switch_rate")


# ------------------------------------------------------------------------------ labels
def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Copy of a TRAIN table with exploratory RUL columns (uncapped and capped)."""
    out = df.copy()
    out["rul"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    out["rul_capped"] = out["rul"].clip(upper=cap)
    return out


# --------------------------------------------------------------------- normalisation
def fit_condition_stats(train: pd.DataFrame, cond: pd.Series, cols: list[str]):
    """Mean and std per operating condition, from training rows only."""
    mu = train[cols].groupby(cond.to_numpy()).mean()
    sd = train[cols].groupby(cond.to_numpy()).std(ddof=0).replace(0, 1.0)
    return mu, sd


def apply_condition_stats(df: pd.DataFrame, cond: pd.Series, cols: list[str], mu, sd) -> pd.DataFrame:
    """Per-condition z-score. Rows whose condition is unknown (-1) become NaN."""
    mean = mu.reindex(cond.to_numpy()).to_numpy()
    std = sd.reindex(cond.to_numpy()).to_numpy()
    return pd.DataFrame((df[cols].to_numpy() - mean) / std, index=df.index, columns=cols)


# ------------------------------------------------------------------------------ stats
def sensor_rul_spearman(norm: pd.DataFrame, rul_capped: pd.Series) -> pd.Series:
    """Spearman correlation of each column with the capped RUL (via ranks).

    Constant columns give NaN. Sign shows direction; size shows how much a sensor
    moves with remaining life (a screening aid, not proof it is a good feature).
    """
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns have no correlation
        return norm.rank().corrwith(rul_capped.rank())


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (0 = same distribution, 1 = disjoint)."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def pick_units(units: pd.Series, k: int = SAMPLE_ENGINES) -> list[int]:
    """k engine numbers spread evenly over the sorted unit ids (deterministic)."""
    ids = np.sort(units.unique())
    if len(ids) <= k:
        return [int(u) for u in ids]
    idx = np.unique(np.linspace(0, len(ids) - 1, k).round().astype(int))
    return [int(ids[i]) for i in idx]


def engine_trend(norm: pd.DataFrame, unit: pd.Series, cycle: pd.Series, n: int = EARLY_CYCLES) -> pd.DataFrame:
    """Per engine and sensor: mean of the last n cycles minus mean of the first n cycles
    (in per-condition z-units). Rows = unit, columns = sensors.
    Engines with fewer than 2n cycles are left out."""
    d = norm.copy()
    d["unit"] = unit.to_numpy()
    d["cycle"] = cycle.to_numpy()
    d = d.sort_values(["unit", "cycle"])
    g = d.groupby("unit")
    cols = list(norm.columns)
    early = g.head(n).groupby("unit")[cols].mean()
    late = g.tail(n).groupby("unit")[cols].mean()
    enough = g.size() >= 2 * n
    return (late - early).loc[enough[enough].index]


def trend_counts(delta: pd.DataFrame, threshold: float = TREND_THRESHOLD) -> pd.DataFrame:
    """Per sensor: number of engines that rise (delta > threshold), fall (delta < -threshold) or stay flat."""
    return pd.DataFrame(
        {
            "rising": (delta > threshold).sum(),
            "falling": (delta < -threshold).sum(),
            "flat": (delta.abs() <= threshold).sum(),
        }
    )


def windows_per_engine(lengths: pd.Series, window: int) -> pd.Series:
    """Number of sliding windows (stride 1) each engine yields for a window length."""
    return (lengths - window + 1).clip(lower=0)


# ----------------------------------------------------------------------------- plots
def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        return None


def band_stats(x: np.ndarray, y: np.ndarray, min_engines: int = 10) -> pd.DataFrame:
    """10%, 50% and 90% quantiles of y at each x, keeping only x values with at
    least `min_engines` observations (one observation per engine per cycle)."""
    g = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"]
    q = g.quantile([0.1, 0.5, 0.9]).unstack()
    return q[g.size().reindex(q.index) >= min_engines]


def plot_degradation(
    subset: str,
    norm: pd.DataFrame,
    train: pd.DataFrame,
    rul: pd.Series,
    sample_units: list[int],
    spearman: pd.Series,
    out: Path,
    aligned: bool = False,
    min_engines: int = 10,
) -> bool:
    """One panel per sensor: value (per-condition z-score) over time.

    Default x-axis: cycle number, starting at 1 on the left. Each engine ends at
    its own failure cycle (a dot marks the last cycle of every coloured engine).
    With aligned=True the x-axis is cycles relative to failure instead (-250 to 0).
    Grey band and black line: 10-90% range and median over all engines still
    running at that x (only where at least `min_engines` engines are left).
    Coloured lines: single engines, named in the legend by unit number.
    """
    plt = _pyplot()
    if plt is None:
        return False
    unit, cycle = train["unit"], train["cycle"]
    max_back = 250
    if aligned:
        x_all, keep = -rul, (rul <= max_back)
        xlabel = "cycles relative to failure (0 = failure; -100 = 100 cycles before failure)"
        xlim = (-max_back, 0)
        title_x = "cycles relative to failure"
    else:
        x_all, keep = cycle, pd.Series(True, index=train.index)
        xlabel = "cycle number (1 = first recorded cycle of an engine; each engine ends at its failure)"
        xlim = (1, int(cycle.max()))
        title_x = "cycle number"
    fig, axes = plt.subplots(5, 5, figsize=(17, 13))
    for ax, col in zip(axes.ravel(), SENSORS):
        q = band_stats(x_all[keep].to_numpy(), norm.loc[keep, col].to_numpy(), min_engines)
        ax.fill_between(q.index, q[0.1], q[0.9], alpha=0.2, color="grey")
        ax.plot(q.index, q[0.5], linewidth=1, color="black")
        for i, u in enumerate(sample_units):
            m = ((unit == u) & keep).to_numpy()
            if not m.any():
                continue
            color = plt.cm.tab10(i % 10)
            ax.plot(x_all[m], norm.loc[m, col], linewidth=0.7, color=color)
            last = int(np.argmax(cycle[m].to_numpy()))
            ax.plot(x_all[m].iloc[last], norm.loc[m, col].iloc[last], "o", markersize=3, color=color)
        ax.set_xlim(*xlim)
        ax.tick_params(labelbottom=True, labelsize=8)
        r = spearman.get(col, float("nan"))
        ax.set_title(f"{col}  (r={r:.2f})" if pd.notna(r) else f"{col}  (constant)", fontsize=9)
    for ax in axes.ravel()[len(SENSORS):]:
        ax.axis("off")
    fig.suptitle(
        f"{subset} train: sensor vs {title_x} (grey band and black line: all engines, 10-90% and median, "
        f"where at least {min_engines} engines remain; coloured: single engines; per-condition z-score)"
    )
    fig.supxlabel(xlabel)
    handles = [plt.Line2D([], [], color=plt.cm.tab10(i % 10), linewidth=1.5) for i in range(len(sample_units))]
    fig.legend(handles, [f"unit {u}" for u in sample_units], loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def plot_engine(subset: str, unit_id: int, train: pd.DataFrame, norm: pd.DataFrame, out: Path) -> bool:
    """All sensors of ONE engine (per-condition z-score) against its cycle number."""
    plt = _pyplot()
    if plt is None:
        return False
    m = (train["unit"] == unit_id).to_numpy()
    if not m.any():
        return False
    cyc = train.loc[m, "cycle"]
    fig, axes = plt.subplots(5, 5, figsize=(17, 13), sharex=True)
    for ax, col in zip(axes.ravel(), SENSORS):
        ax.plot(cyc, norm.loc[m, col], linewidth=0.8)
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelbottom=True, labelsize=8)
    for ax in axes.ravel()[len(SENSORS):]:
        ax.axis("off")
    fig.suptitle(f"{subset} train, unit {unit_id} ({int(cyc.max())} cycles): every sensor over its life (per-condition z-score)")
    fig.supxlabel("cycle")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def plot_regime_effect(subset: str, train: pd.DataFrame, cond: pd.Series, norm: pd.DataFrame, out: Path, sensor: str = "sensor_2") -> bool:
    """For one engine: condition id, raw sensor and per-condition normalised sensor over cycles."""
    plt = _pyplot()
    if plt is None:
        return False
    unit = int(train["unit"].min())
    m = (train["unit"] == unit).to_numpy()
    cyc = train.loc[m, "cycle"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].step(cyc, cond[m], where="post")
    ax[0].set_ylabel("condition id")
    ax[1].plot(cyc, train.loc[m, sensor], linewidth=0.8)
    ax[1].set_ylabel(f"{sensor} (raw)")
    ax[2].plot(cyc, norm.loc[m, sensor], linewidth=0.8)
    ax[2].set_ylabel(f"{sensor} (per-condition z)")
    ax[2].set_xlabel("cycle")
    fig.suptitle(f"{subset} train, unit {unit}: operating condition and one sensor")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def plot_node_sizes(table: pd.DataFrame, out: Path) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(table["subset"], table["train_engines"])
    ax[0].set_title("training engines per node")
    for w in WINDOW_LENGTHS:
        ax[1].plot(table["subset"], table[f"train_windows_L{w}"], marker="o", label=f"window {w}")
    ax[1].set_title("training windows per node (stride 1)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def plot_trend_hist(deltas: dict, out: Path) -> bool:
    """Histogram per subset and sensor of each engine's early-to-late change.
    Two humps (one positive, one negative) mean two groups of engines."""
    plt = _pyplot()
    if plt is None:
        return False
    subsets, cols = list(deltas), HIST_SENSORS
    fig, axes = plt.subplots(len(subsets), len(cols), figsize=(3 * len(cols), 2.4 * len(subsets)), sharey="row", squeeze=False)
    for r, sub in enumerate(subsets):
        for c, col in enumerate(cols):
            ax = axes[r][c]
            ax.hist(deltas[sub][col].dropna(), bins=30)
            ax.axvline(0, color="black", linewidth=0.6)
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_title(col, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{sub}\nengines")
    fig.suptitle("Per-engine change from early to late life (z-units). Two humps = two groups of engines.")
    fig.supxlabel(f"mean of the last {EARLY_CYCLES} cycles minus mean of the first {EARLY_CYCLES} cycles")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------- main
def explore_subset(subset: str, raw_dir: Path | None, out_dir: Path, units: list[int] | None = None, aligned: bool = False) -> dict:
    train = cmapss.load_split(subset, "train", raw_dir)
    test = cmapss.load_split(subset, "test", raw_dir)
    cond_tr, cond_te = condition_ids(train, test)
    unknown_test = int((cond_te == -1).sum())

    mu, sd = fit_condition_stats(train, cond_tr, SENSORS)
    norm_tr = apply_condition_stats(train, cond_tr, SENSORS, mu, sd)
    norm_te = apply_condition_stats(test, cond_te, SENSORS, mu, sd)

    tr = add_rul(train)
    spearman = sensor_rul_spearman(norm_tr, tr["rul_capped"])

    sw = regime_switch_rate(train, cond_tr)
    trend = engine_trend(norm_tr, train["unit"], train["cycle"])

    early_tr = norm_tr[(train["cycle"] <= EARLY_CYCLES).to_numpy()]
    early_te = norm_te[(test["cycle"] <= EARLY_CYCLES).to_numpy()]
    ks = pd.Series({c: ks_statistic(early_tr[c].to_numpy(), early_te[c].to_numpy()) for c in SENSORS})

    train_len = train.groupby("unit")["cycle"].max()
    test_len = test.groupby("unit")["cycle"].max()
    sizes = {
        "subset": subset,
        "train_engines": int(len(train_len)),
        "train_rows": int(len(train)),
        "test_engines": int(len(test_len)),
        "test_rows": int(len(test)),
    }
    for w in WINDOW_LENGTHS:
        sizes[f"train_windows_L{w}"] = int(windows_per_engine(train_len, w).sum())
        sizes[f"test_engines_shorter_than_L{w}"] = int((test_len < w).sum())

    sample_units = pick_units(train["unit"])
    detail_units = units if units else [int(train["unit"].min())]
    made_plots = []
    if plot_degradation(subset, norm_tr, train, tr["rul"], sample_units, spearman, out_dir / f"{subset}_degradation.png"):
        made_plots.append(f"{subset}_degradation.png")
    if aligned and plot_degradation(subset, norm_tr, train, tr["rul"], sample_units, spearman, out_dir / f"{subset}_degradation_aligned.png", aligned=True):
        made_plots.append(f"{subset}_degradation_aligned.png")
    for u in detail_units:
        if plot_engine(subset, u, train, norm_tr, out_dir / f"{subset}_unit{u}_sensors.png"):
            made_plots.append(f"{subset}_unit{u}_sensors.png")
    if cond_tr.nunique() > 1 and plot_regime_effect(subset, train, cond_tr, norm_tr, out_dir / f"{subset}_regime_effect.png"):
        made_plots.append(f"{subset}_regime_effect.png")

    return {
        "sizes": sizes,
        "spearman": spearman.rename(subset),
        "ks": ks.rename(subset),
        "switch": sw,
        "trend": trend,
        "lengths": pd.concat(
            [
                train_len.rename("cycles").reset_index().assign(subset=subset, split="train"),
                test_len.rename("cycles").reset_index().assign(subset=subset, split="test"),
            ]
        )[["subset", "split", "unit", "cycles"]],
        "sample_units": sample_units,
        "n_conditions": int(cond_tr.nunique()),
        "unknown_test_condition_rows": unknown_test,
        "plots": made_plots,
    }


def main(raw_dir: Path | None = None, out_dir: Path | None = None, units: list[int] | None = None, aligned: bool = False) -> None:
    out_dir = Path(out_dir or Path(__file__).resolve().parents[2] / "results" / "data_understanding")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [explore_subset(s, raw_dir, out_dir, units, aligned) for s in cmapss.SUBSETS]

    sizes = pd.DataFrame([r["sizes"] for r in results])
    sizes.to_csv(out_dir / "node_sizes.csv", index=False)
    pd.concat([r["lengths"] for r in results]).to_csv(out_dir / "engine_lengths.csv", index=False)
    spearman = pd.concat([r["spearman"] for r in results], axis=1)
    spearman.to_csv(out_dir / "sensor_vs_rul_spearman.csv")
    ks = pd.concat([r["ks"] for r in results], axis=1)
    ks.to_csv(out_dir / "train_vs_test_early_ks.csv")
    switch = pd.DataFrame(
        {
            r["sizes"]["subset"]: {
                "conditions": r["n_conditions"],
                "switch_rate_min": r["switch"].min(),
                "switch_rate_median": r["switch"].median(),
                "switch_rate_max": r["switch"].max(),
                "test_rows_with_unseen_condition": r["unknown_test_condition_rows"],
            }
            for r in results
        }
    ).T
    switch.to_csv(out_dir / "regime_switching.csv")
    plot_node_sizes(sizes, out_dir / "node_sizes.png")
    deltas = {r["sizes"]["subset"]: r["trend"] for r in results}
    counts = pd.concat({sub: trend_counts(d) for sub, d in deltas.items()}, names=["subset", "sensor"]).reset_index()
    counts.to_csv(out_dir / "engine_trend_counts.csv", index=False)
    trend_view = pd.DataFrame({sub: trend_counts(d).astype(int).astype(str).agg("/".join, axis=1) for sub, d in deltas.items()})
    plot_trend_hist(deltas, out_dir / "engine_trend_hist.png")

    print("# C-MAPSS input exploration (numbers only)\n")
    print("## Node sizes (engines, rows, sliding windows)\n")
    print(sizes.to_string(index=False))
    print("\n## Operating-condition switching per engine (share of cycles where the condition changes)\n")
    print(switch.round(3).to_string())
    print("\n## Spearman correlation of each sensor with capped RUL (per-condition z-score)\n")
    print(spearman.round(2).to_string())
    print(f"\n## Engines per sensor that rise / fall / stay flat from early to late life (counts: rising/falling/flat; threshold {TREND_THRESHOLD} z-units, first vs last {EARLY_CYCLES} cycles)\n")
    print(trend_view.to_string())
    print("\n## Train vs test early-life (first 30 cycles) KS statistic per sensor\n")
    print(ks.round(2).to_string())
    print("\n## Engines drawn as coloured lines in each degradation plot (unit numbers)\n")
    for r in results:
        print(f"{r['sizes']['subset']}: {r['sample_units']}")
    print(f"\nFiles written to: {out_dir}  (engine_lengths.csv lists every engine and its number of cycles)")
    plots = [p for r in results for p in r["plots"]]
    if not plots:
        print("No plots were made (matplotlib not installed?). Install with: pip install -e \".[analysis]\"")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=None, help="folder with the raw C-MAPSS files")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: results/data_understanding)")
    ap.add_argument("--units", type=int, nargs="*", default=None, help="engine numbers for the one-engine plots (default: unit 1)")
    ap.add_argument("--aligned", action="store_true", help="also write the degradation plots with x = cycles relative to failure")
    args = ap.parse_args()
    main(args.raw, args.out, args.units, args.aligned)
