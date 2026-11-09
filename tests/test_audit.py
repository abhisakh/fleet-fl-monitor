"""Tests for the C-MAPSS audit functions, using small hand-built files (run in CI)."""

import pandas as pd

from loader import audit, cmapss


def _row(unit, cycle, s1=0.0, s2=0.0, s3=100.0):
    # sensor_1 is constant; the other sensors change with the cycle
    sensors = [518.67] + [float(i) + 0.1 * cycle for i in range(2, 22)]
    values = [unit, cycle, s1, s2, s3] + sensors
    return " ".join(str(v) for v in values) + "  "


def _write_toy(tmp_path):
    # train: engine 1 has 3 cycles, engine 2 has 2 cycles (engine 2 in a second condition)
    train = [_row(1, 1), _row(1, 2), _row(1, 3), _row(2, 1, 10.0, 0.25), _row(2, 2, 10.0, 0.25)]
    # test: engine 1 observed 2 cycles, engine 2 observed 1 cycle
    test = [_row(1, 1), _row(1, 2), _row(2, 1, 10.0, 0.25)]
    (tmp_path / "train_FD001.txt").write_text("\n".join(train) + "\n")
    (tmp_path / "test_FD001.txt").write_text("\n".join(test) + "\n")
    (tmp_path / "RUL_FD001.txt").write_text("5 \n7 \n")


def test_engine_lengths_and_conditions(tmp_path):
    _write_toy(tmp_path)
    train = cmapss.load_split("FD001", "train", raw_dir=tmp_path)
    assert audit.engine_lengths(train).tolist() == [3, 2]
    cond = audit.operating_conditions(train)
    assert len(cond) == 2
    assert cond.sum() == 5


def test_constant_columns(tmp_path):
    _write_toy(tmp_path)
    train = cmapss.load_split("FD001", "train", raw_dir=tmp_path)
    assert audit.constant_columns(train) == ["setting_3", "sensor_1"]


def test_negative_zero_noise_counts_as_one_condition():
    df = pd.DataFrame(
        {
            "setting_1": [-0.0007, 0.0019, -0.0043],
            "setting_2": [-0.0004, -0.0003, 0.0003],
            "setting_3": [100.0, 100.0, 100.0],
        }
    )
    assert len(audit.operating_conditions(df)) == 1


def test_audit_subset_numbers(tmp_path):
    _write_toy(tmp_path)
    r = audit.audit_subset("FD001", raw_dir=tmp_path)
    assert (r["train_engines"], r["train_rows"]) == (2, 5)
    assert (r["test_engines"], r["test_rows"]) == (2, 3)
    assert r["train_life"] == (2.0, 2.5, 3.0)
    assert r["test_observed"] == (1.0, 1.5, 2.0)
    assert r["test_rul"] == (5.0, 6.0, 7.0)
    # full life = observed + RUL: engine 1 -> 2 + 5 = 7, engine 2 -> 1 + 7 = 8
    assert r["test_full_life"] == (7.0, 7.5, 8.0)
    assert r["duplicate_unit_cycle_rows"] == 0
    assert len(r["conditions_train"]) == 2


def test_report_mentions_key_numbers(tmp_path):
    _write_toy(tmp_path)
    text = audit.format_report([audit.audit_subset("FD001", raw_dir=tmp_path)])
    assert "## FD001" in text
    assert "Train: 2 engines, 5 rows" in text
    assert "Constant columns in train: setting_3, sensor_1" in text
