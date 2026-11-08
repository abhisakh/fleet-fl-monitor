"""Step 1b tests: C-MAPSS loader.

Toy tests run everywhere (including CI). Tests on the real raw files are skipped
when data/raw/cmapss/ is absent, because raw data is never committed.
"""

import pytest

from loader import cmapss

RAW_AVAILABLE = (cmapss.DEFAULT_RAW_DIR / "train_FD001.txt").is_file()
needs_raw = pytest.mark.skipif(not RAW_AVAILABLE, reason="raw C-MAPSS data not present")


def _row(unit, cycle):
    values = [unit, cycle] + [0.5] * 3 + [float(i) for i in range(1, 22)]
    return " ".join(str(v) for v in values) + "  "  # trailing spaces, as in the raw files


# ---- toy tests (hand-built files) ----------------------------------------------

def test_toy_split_has_26_named_columns_and_no_empty_columns(tmp_path):
    lines = [_row(1, 1), _row(1, 2), _row(1, 3), _row(2, 1), _row(2, 2)]
    (tmp_path / "train_FD001.txt").write_text("\n".join(lines) + "\n")
    df = cmapss.load_split("FD001", "train", raw_dir=tmp_path)
    assert list(df.columns) == cmapss.COLUMNS
    assert len(df) == 5
    assert df["unit"].tolist() == [1, 1, 1, 2, 2]
    assert df["cycle"].tolist() == [1, 2, 3, 1, 2]
    assert df["sensor_21"].iloc[0] == 21.0


def test_toy_rul_is_indexed_from_one(tmp_path):
    (tmp_path / "RUL_FD001.txt").write_text("112 \n98 \n69 \n")
    rul = cmapss.load_rul("FD001", raw_dir=tmp_path)
    assert rul.index.tolist() == [1, 2, 3]
    assert rul.tolist() == [112, 98, 69]


def test_wrong_column_count_is_rejected(tmp_path):
    (tmp_path / "train_FD001.txt").write_text("1 1 0.1 0.2\n")
    with pytest.raises(ValueError, match="expected 26 columns"):
        cmapss.load_split("FD001", "train", raw_dir=tmp_path)


def test_unknown_subset_and_missing_file(tmp_path):
    with pytest.raises(ValueError):
        cmapss.load_split("FD009", "train", raw_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        cmapss.load_split("FD001", "train", raw_dir=tmp_path)


# ---- tests on the real raw files -----------------------------------------------

def _count_data_lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


@needs_raw
@pytest.mark.parametrize("split", cmapss.SPLITS)
def test_fd001_row_count_matches_raw_file(split):
    df = cmapss.load_split("FD001", split)
    raw_lines = _count_data_lines(cmapss.DEFAULT_RAW_DIR / f"{split}_FD001.txt")
    assert len(df) == raw_lines


@needs_raw
def test_fd001_engine_counts():
    # 100 train and 100 test engines, per NASA's readme.txt for FD001
    assert cmapss.load_split("FD001", "train")["unit"].nunique() == 100
    assert cmapss.load_split("FD001", "test")["unit"].nunique() == 100


@needs_raw
@pytest.mark.parametrize("subset", cmapss.SUBSETS)
@pytest.mark.parametrize("split", cmapss.SPLITS)
def test_units_and_cycles_are_contiguous(subset, split):
    df = cmapss.load_split(subset, split)
    units = sorted(df["unit"].unique())
    assert units == list(range(1, len(units) + 1))
    for unit, g in df.groupby("unit"):
        assert g["cycle"].tolist() == list(range(1, len(g) + 1)), f"{subset} {split} unit {unit}"


@needs_raw
@pytest.mark.parametrize("subset", cmapss.SUBSETS)
def test_rul_has_one_value_per_test_engine(subset):
    n_test_units = cmapss.load_split(subset, "test")["unit"].nunique()
    rul = cmapss.load_rul(subset)
    assert len(rul) == n_test_units
    assert (rul >= 0).all()
