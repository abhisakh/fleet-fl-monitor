"""Prepare the C-MAPSS node datasets (sub-steps 1c to 1e).

One node = one subset (FD001 to FD004) = one car company with its own engines.
For each node this module
  1. computes RUL labels per training engine (raw and capped),
  2. splits the node's TRAINING ENGINES into train and validation engines (never rows),
  3. fits per-operating-condition mean and std on the train engines only and
     normalises train, validation and test rows with them,
  4. builds sliding windows inside each engine (a window never mixes engines),
  5. builds ONE window per test engine (its last cycles; left-padded if the engine is
     shorter than the window) with the true RUL from RUL_FDxxx.txt.

All choices live in PrepConfig. The defaults are PROPOSED defaults adopted to proceed
(see design.md section 5a and the progress log); change them there, not in the code.

Run:  PYTHONPATH=src python -m loader.prep      (writes data/processed/, git-ignored)
Nothing here reads or changes anything outside the raw folder and data/processed/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import cmapss
from .explore import condition_ids  # rounded operating-condition ids, defined from training rows

DEFAULT_FEATURES = tuple(f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21))
DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


@dataclass(frozen=True)
class PrepConfig:
    features: tuple = DEFAULT_FEATURES  # 14 sensors; one shared set for all nodes
    window: int = 30  # cycles per input window
    rul_cap: int = 125  # training target is min(RUL, rul_cap)
    val_fraction: float = 0.2  # share of a node's training ENGINES used for validation
    seed: int = 0  # seed of the engine split


@dataclass
class NodeData:
    subset: str
    config: PrepConfig
    X_train: np.ndarray  # (n, window, n_features) float32
    y_train: np.ndarray  # capped RUL at the last cycle of each window
    y_train_raw: np.ndarray  # uncapped RUL
    units_train: np.ndarray  # engine number of each window
    X_val: np.ndarray
    y_val: np.ndarray
    y_val_raw: np.ndarray
    units_val: np.ndarray
    X_test: np.ndarray  # one window per test engine
    y_test: np.ndarray  # true RUL capped at rul_cap (same scale as the training target)
    y_test_raw: np.ndarray  # true RUL from RUL_FDxxx.txt, uncapped
    units_test: np.ndarray
    padded_test: np.ndarray  # True where the test engine had fewer cycles than the window
    n_obs_test: np.ndarray  # observed cycles of each test engine
    cond_keys: list  # operating-condition keys, in the order of the stats below
    cond_mean: np.ndarray  # (n_conditions, n_features)
    cond_std: np.ndarray
    faults: object = None  # ground truth (DataFrame) of faults injected into the TRAINING engines; experiments only, never saved


# ------------------------------------------------------------------ labels (1c)
def rul_labels(df: pd.DataFrame, cap: int) -> tuple[pd.Series, pd.Series]:
    """RUL at every cycle of a TRAIN table: (last cycle of the engine - cycle), raw and capped.
    The table must hold complete engines (as the training files do)."""
    raw = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return raw, raw.clip(upper=cap)


# ------------------------------------------------------------------ split (1d)
def split_engines(units: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split engine numbers into (train, validation), reproducible from the seed."""
    ids = np.sort(np.unique(units))
    perm = np.random.default_rng(seed).permutation(ids)
    n_val = int(round(len(ids) * val_fraction))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


# ------------------------------------------------------------------ normalisation (1d)
def fit_condition_stats(values: pd.DataFrame, cond: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and std per operating condition. Raises if a feature is constant within a condition
    (constant columns must be dropped BEFORE normalising)."""
    mu = values.groupby(cond.to_numpy()).mean()
    sd = values.groupby(cond.to_numpy()).std(ddof=0)
    if (sd == 0).any().any():
        bad = sd.columns[(sd == 0).any()].tolist()
        raise ValueError(f"constant feature(s) within an operating condition: {bad}; drop them first")
    return mu, sd


def apply_condition_stats(values: pd.DataFrame, cond: pd.Series, mu: pd.DataFrame, sd: pd.DataFrame) -> np.ndarray:
    """Per-condition z-score. Raises on an operating condition not seen when fitting."""
    c = cond.to_numpy()
    if (c == -1).any():
        raise ValueError(f"{int((c == -1).sum())} rows have an operating condition not seen in the training engines")
    return (values.to_numpy(dtype=float) - mu.loc[c].to_numpy()) / sd.loc[c].to_numpy()


# ------------------------------------------------------------------ windows (1d)
def make_windows(values: np.ndarray, window: int) -> np.ndarray:
    """(T, F) -> (T - window + 1, window, F), stride 1, in time order."""
    t = values.shape[0]
    if t < window:
        raise ValueError(f"engine has {t} cycles, fewer than the window ({window})")
    idx = np.arange(window)[None, :] + np.arange(t - window + 1)[:, None]
    return values[idx]


def last_window(values: np.ndarray, window: int) -> tuple[np.ndarray, bool]:
    """The last `window` rows; if the engine has fewer rows, repeat its first row at the front.
    Returns (window array, padded flag)."""
    t = values.shape[0]
    if t >= window:
        return values[-window:], False
    return np.concatenate([np.repeat(values[:1], window - t, axis=0), values], axis=0), True


# ------------------------------------------------------------------ one node (1e)
def _engine_windows(z: np.ndarray, rows: np.ndarray, raw: np.ndarray, cap: int, window: int, unit_of: np.ndarray):
    xs, ys_raw, us = [], [], []
    for u in np.unique(unit_of[rows]):
        r = rows[unit_of[rows] == u]
        w = make_windows(z[r], window)
        xs.append(w)
        ys_raw.append(raw[r][window - 1 :])
        us.append(np.full(len(w), u))
    x = np.concatenate(xs).astype(np.float32)
    y_raw = np.concatenate(ys_raw).astype(np.float32)
    return x, np.minimum(y_raw, cap).astype(np.float32), y_raw, np.concatenate(us)


def _inject_into_training_engines(train, raw_rul, feats, tr_units, cond_all, injector, seed):
    """Apply an engine-level injector (see faults/engine_faults.py) to the node's TRAINING engines only.

    This is the hook for the damage experiments (design.md Step 5): the corrupted engines then go through
    normalisation, windowing and local training like any other engine, which is what happens when Gate 1
    misses a fault. The injector gets the same table layout as in `loader.extract` (unit, cycle, settings,
    features as float, condition, rul) and may change sensor values and the RUL label of the engines it is
    given. Validation engines, the row order and the columns must stay as they are (checked). Returns
    (modified train table, modified raw RUL labels, truth table).
    """
    table = train[["unit", "cycle", *cmapss.SETTING_COLS, *feats]].copy()
    table[feats] = table[feats].astype("float64")
    table["condition"] = cond_all.to_numpy()
    table["rul"] = raw_rul.to_numpy()
    new, truth = injector(table.copy(), np.asarray(tr_units), np.random.default_rng(seed))
    if list(new.columns) != list(table.columns) or len(new) != len(table):
        raise ValueError("the injector changed the columns or the number of rows")
    if not (np.array_equal(new["unit"].to_numpy(), table["unit"].to_numpy())
            and np.array_equal(new["cycle"].to_numpy(), table["cycle"].to_numpy())):
        raise ValueError("the injector changed the row order")
    held_out = ~table["unit"].isin(tr_units).to_numpy()
    if not new.loc[held_out].equals(table.loc[held_out]):
        raise ValueError("the injector changed validation engines; it may only change training engines")
    if len(truth) and not set(int(u) for u in truth["unit"]).issubset(set(int(u) for u in tr_units)):
        raise ValueError("the injector reports faults on engines that are not training engines")
    train = train.copy()
    train[feats] = new[feats].to_numpy()
    return train, pd.Series(new["rul"].to_numpy(), index=train.index), truth


def build_node(
    subset: str,
    cfg: PrepConfig = PrepConfig(),
    raw_dir: Path | None = None,
    injector=None,
    inject_seed: int = 0,
    fit_stats_on: str = "modified",
) -> NodeData:
    """One node's datasets. With the defaults nothing changes.

    `injector` (optional, damage experiments only): an engine-level fault injector applied to the node's
    TRAINING engines before normalisation and windowing; the ground truth is returned in `NodeData.faults`.
    Validation and test engines are never modified. `fit_stats_on` says where the per-condition mean and std
    come from when an injector is used: "modified" (default: the node normalises whatever data it has, faults
    included) or "clean" (the statistics of the unmodified training engines, a sensitivity check).
    """
    if fit_stats_on not in ("modified", "clean"):
        raise ValueError(f"fit_stats_on must be 'modified' or 'clean', got {fit_stats_on!r}")
    feats = list(cfg.features)
    train = cmapss.load_split(subset, "train", raw_dir).sort_values(["unit", "cycle"]).reset_index(drop=True)
    test = cmapss.load_split(subset, "test", raw_dir).sort_values(["unit", "cycle"]).reset_index(drop=True)
    rul_true = cmapss.load_rul(subset, raw_dir)
    if set(rul_true.index) != set(test["unit"].unique()):
        raise ValueError(f"{subset}: RUL file units do not match the test file units")

    raw_rul, _ = rul_labels(train, cfg.rul_cap)
    tr_units, va_units = split_engines(train["unit"].to_numpy(), cfg.val_fraction, cfg.seed)
    fit_rows = train[train["unit"].isin(tr_units)]

    # operating-condition ids and statistics come from the TRAIN engines only
    cond_fit, cond_train_all = condition_ids(fit_rows, train)
    _, cond_test = condition_ids(fit_rows, test)
    faults = None
    fit_values = fit_rows[feats]  # the unmodified training engines
    if injector is not None:
        train, raw_rul, faults = _inject_into_training_engines(
            train, raw_rul, feats, tr_units, cond_train_all, injector, inject_seed
        )
        if fit_stats_on == "modified":
            fit_values = train.loc[fit_rows.index, feats]
    mu, sd = fit_condition_stats(fit_values, cond_fit)
    z_train = apply_condition_stats(train[feats], cond_train_all, mu, sd)
    z_test = apply_condition_stats(test[feats], cond_test, mu, sd)

    unit_of = train["unit"].to_numpy()
    raw = raw_rul.to_numpy()
    rows_tr = np.flatnonzero(np.isin(unit_of, tr_units))
    rows_va = np.flatnonzero(np.isin(unit_of, va_units))
    Xtr, ytr, ytr_raw, utr = _engine_windows(z_train, rows_tr, raw, cfg.rul_cap, cfg.window, unit_of)
    if len(rows_va):
        Xva, yva, yva_raw, uva = _engine_windows(z_train, rows_va, raw, cfg.rul_cap, cfg.window, unit_of)
    else:
        Xva = np.zeros((0, cfg.window, len(feats)), np.float32)
        yva = yva_raw = np.zeros(0, np.float32)
        uva = np.zeros(0, int)

    test_units = np.sort(test["unit"].unique())
    t_unit = test["unit"].to_numpy()
    xs, padded, n_obs = [], [], []
    for u in test_units:
        w, p = last_window(z_test[t_unit == u], cfg.window)
        xs.append(w)
        padded.append(p)
        n_obs.append(int((t_unit == u).sum()))
    y_test_raw = rul_true.loc[test_units].to_numpy().astype(np.float32)

    return NodeData(
        subset=subset,
        config=cfg,
        X_train=Xtr, y_train=ytr, y_train_raw=ytr_raw, units_train=utr,
        X_val=Xva, y_val=yva, y_val_raw=yva_raw, units_val=uva,
        X_test=np.stack(xs).astype(np.float32),
        y_test=np.minimum(y_test_raw, cfg.rul_cap).astype(np.float32),
        y_test_raw=y_test_raw,
        units_test=test_units,
        padded_test=np.array(padded),
        n_obs_test=np.array(n_obs),
        cond_keys=[int(k) for k in mu.index],
        cond_mean=mu.to_numpy(), cond_std=sd.to_numpy(),
        faults=faults,
    )


# ------------------------------------------------------------------ save / load / report
_ARRAYS = ["X_train", "y_train", "y_train_raw", "units_train", "X_val", "y_val", "y_val_raw", "units_val",
           "X_test", "y_test", "y_test_raw", "units_test", "padded_test", "n_obs_test", "cond_mean", "cond_std"]


def save_node(node: NodeData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"subset": node.subset, "config": asdict(node.config), "cond_keys": node.cond_keys})
    np.savez_compressed(path, meta=np.array(meta), **{k: getattr(node, k) for k in _ARRAYS})


def load_node(path: Path) -> NodeData:
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        arrays = {k: f[k] for k in _ARRAYS}
    cfg = meta["config"]
    cfg["features"] = tuple(cfg["features"])
    return NodeData(subset=meta["subset"], config=PrepConfig(**cfg), cond_keys=meta["cond_keys"], **arrays)


def fingerprint(node: NodeData) -> str:
    """Short hash of the training windows: equal fingerprints = identical training data."""
    return hashlib.sha256(np.ascontiguousarray(node.X_train).tobytes()).hexdigest()[:12]


def summary(node: NodeData) -> dict:
    return {
        "subset": node.subset,
        "train_engines": int(len(np.unique(node.units_train))),
        "val_engines": int(len(np.unique(node.units_val))),
        "test_engines": int(len(node.units_test)),
        "train_windows": int(len(node.X_train)),
        "val_windows": int(len(node.X_val)),
        "test_padded": int(node.padded_test.sum()),
        "y_train_min": float(node.y_train.min()),
        "y_train_max": float(node.y_train.max()),
        "y_train_mean": round(float(node.y_train.mean()), 1),
        "x_mean_abs_max": round(float(np.abs(node.X_train.mean(axis=(0, 1))).max()), 3),
        "x_std_min": round(float(node.X_train.std(axis=(0, 1)).min()), 3),
        "x_std_max": round(float(node.X_train.std(axis=(0, 1)).max()), 3),
        "fingerprint": fingerprint(node),
    }


def main(raw_dir: Path | None = None, out_dir: Path | None = None, cfg: PrepConfig = PrepConfig()) -> None:
    out_dir = Path(out_dir or DEFAULT_PROCESSED_DIR)
    rows = []
    for subset in cmapss.SUBSETS:
        node = build_node(subset, cfg, raw_dir)
        save_node(node, out_dir / f"{subset}.npz")
        rows.append(summary(node))
    print("# C-MAPSS node datasets (numbers only)\n")
    print(f"config: window={cfg.window}, rul_cap={cfg.rul_cap}, val_fraction={cfg.val_fraction}, seed={cfg.seed}, "
          f"{len(cfg.features)} features: {', '.join(f.replace('sensor_', '') for f in cfg.features)}\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nFiles written to: {out_dir} (git-ignored). Input shape per sample: ({cfg.window}, {len(cfg.features)}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=None, help="folder with the raw C-MAPSS files")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: data/processed)")
    args = ap.parse_args()
    main(args.raw, args.out)
