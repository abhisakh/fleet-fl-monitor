"""NASA C-MAPSS (turbofan) loader: reads the raw text files into tables.

Raw files live in data/raw/cmapss/ (git-ignored). Each data row has 26 numbers
separated by spaces, with trailing spaces: unit, cycle, 3 operational settings,
21 sensors. This module only reads and checks files; labels and windowing come later.
"""

from pathlib import Path

import pandas as pd

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SPLITS = ("train", "test")

SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]

DEFAULT_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "cmapss"


def _check_subset(subset: str) -> None:
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; expected one of {SUBSETS}")


def _read_numbers(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing raw file: {path}")
    # Split on any run of whitespace so trailing spaces do not create empty columns.
    return pd.read_csv(path, sep=r"\s+", header=None)


def load_split(subset: str, split: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load train_<subset>.txt or test_<subset>.txt with named columns."""
    _check_subset(subset)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    path = Path(raw_dir or DEFAULT_RAW_DIR) / f"{split}_{subset}.txt"
    df = _read_numbers(path)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, found {df.shape[1]}")
    if df.isna().any().any():
        raise ValueError(f"{path.name}: contains missing values")
    df.columns = COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_rul(subset: str, raw_dir: Path | None = None) -> pd.Series:
    """Load RUL_<subset>.txt: true remaining cycles for each test engine.

    Returned series is indexed by unit number (1..N, as in the test file).
    """
    _check_subset(subset)
    path = Path(raw_dir or DEFAULT_RAW_DIR) / f"RUL_{subset}.txt"
    df = _read_numbers(path)
    if df.shape[1] != 1:
        raise ValueError(f"{path.name}: expected 1 column, found {df.shape[1]}")
    if df.isna().any().any():
        raise ValueError(f"{path.name}: contains missing values")
    rul = df[0].astype(int)
    rul.index = pd.RangeIndex(1, len(rul) + 1, name="unit")
    rul.name = "rul"
    return rul
