"""Raw data extraction point for Gate 1 (node, engine level).

Gate 1 must see RAW per-cycle engine data (raw sensor values, operating-condition id, cycle, RUL
label), not the saved windows: those hold only per-condition z-scores, so for example a stuck
sensor is invisible in FD002 and FD004, where the condition changes in about 82 percent of cycles.

`extract_node` reads one node's training file and returns an `Extraction`:
  clean        raw cycles of all engines, never modified;
  table        what the node hands to Gate 1: equal to `clean`, or with injected faults;
  truth        one row per injected fault (unit, family, sensor, start_cycle, strength);
  calib_units  engines used to calibrate the gate (always clean): the node's training engines
               of the usual 80/20 engine split (same seed as `prep.build_node`);
  score_units  the engines the gate is scored on: the validation engines of that split.

THE INJECTION POINT: pass `injector=` (see `faults/engine_faults.py`). An injector has the form
    injector(table, eligible_units, rng) -> (new_table, truth)
It may only change sensor or label values of `eligible_units` (= score_units); the extraction
checks that calibration engines, the row order and the columns are unchanged.

Condition ids come from the calibration engines only (as in `prep.build_node`). Nothing here
changes the raw files or the saved windows. Limits: the scoring set is only the node's validation
engines (use several split seeds to score more engines); test engines are not used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import cmapss
from .explore import condition_ids
from .prep import PrepConfig, rul_labels, split_engines

TRUTH_COLUMNS = ["unit", "family", "sensor", "start_cycle", "strength"]
Injector = Callable[[pd.DataFrame, np.ndarray, np.random.Generator], tuple[pd.DataFrame, pd.DataFrame]]


@dataclass
class Extraction:
    subset: str
    features: tuple
    clean: pd.DataFrame
    table: pd.DataFrame
    truth: pd.DataFrame
    calib_units: np.ndarray
    score_units: np.ndarray


def extract_from_table(
    subset: str,
    train: pd.DataFrame,
    cfg: PrepConfig = PrepConfig(),
    injector: Injector | None = None,
    seed: int = 0,
) -> Extraction:
    """Same as `extract_node` but from an already loaded raw training table (used by tests)."""
    feats = list(cfg.features)
    train = train.sort_values(["unit", "cycle"]).reset_index(drop=True)
    calib, score = split_engines(train["unit"].to_numpy(), cfg.val_fraction, cfg.seed)
    fit_rows = train[train["unit"].isin(calib)]
    _, cond_all = condition_ids(fit_rows, train)
    if (cond_all == -1).any():
        raise ValueError(f"{subset}: rows with an operating condition not seen in the calibration engines")
    raw_rul, _ = rul_labels(train, cfg.rul_cap)

    clean = train[["unit", "cycle", *cmapss.SETTING_COLS, *feats]].copy()
    clean[feats] = clean[feats].astype("float64")  # integer-valued raw sensors (for example sensor_17) must not stay int64
    clean["condition"] = cond_all.to_numpy()
    clean["rul"] = raw_rul.to_numpy()

    table, truth = clean.copy(), pd.DataFrame(columns=TRUTH_COLUMNS)
    if injector is not None:
        table, truth = injector(clean.copy(), score, np.random.default_rng(seed))
        if list(table.columns) != list(clean.columns) or len(table) != len(clean):
            raise ValueError("the injector changed the columns or the number of rows")
        if not np.array_equal(table["unit"].to_numpy(), clean["unit"].to_numpy()) or not np.array_equal(
            table["cycle"].to_numpy(), clean["cycle"].to_numpy()
        ):
            raise ValueError("the injector changed the row order")
        calib_rows = clean["unit"].isin(calib).to_numpy()
        if not table.loc[calib_rows].equals(clean.loc[calib_rows]):
            raise ValueError("the injector changed calibration engines; it may only change score engines")
        if len(truth) and not set(truth["unit"]).issubset(set(int(u) for u in score)):
            raise ValueError("the injector reports faults on engines that are not score engines")
    return Extraction(subset, tuple(feats), clean, table, truth, calib, score)


def extract_node(
    subset: str,
    cfg: PrepConfig = PrepConfig(),
    raw_dir: Path | None = None,
    injector: Injector | None = None,
    seed: int = 0,
) -> Extraction:
    """Raw extraction point of one node: read the training file, optionally inject faults."""
    train = cmapss.load_split(subset, "train", raw_dir)
    return extract_from_table(subset, train, cfg, injector, seed)
