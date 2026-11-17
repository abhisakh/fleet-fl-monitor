"""Spec tests for the damage-experiment hook of `loader.prep.build_node` (arguments `injector`,
`inject_seed`, `fit_stats_on`; `NodeData.faults`).

What must hold: the injector sees exactly the node's TRAINING engines, validation and test data are never
modified, the corrupted engines go through normalisation and windowing like any other engine, a
misbehaving injector is rejected, and without an injector nothing changes. Synthetic tiny raw files are
used; one test on the real FD001 file is skipped when the raw data is absent.
"""

import numpy as np
import pandas as pd
import pytest

from faults import engine_faults
from loader import cmapss, prep
from loader.extract import TRUTH_COLUMNS
from test_prep import _cfg, _write_raw


def _truth(units, family="toy", sensor="sensor_2", strength=0.0):
    return pd.DataFrame(
        {"unit": [int(u) for u in units], "family": family, "sensor": sensor, "start_cycle": 1, "strength": strength},
        columns=TRUTH_COLUMNS,
    )


def offset_all(sensor, delta, seen=None):
    """Toy injector: add `delta` to one sensor of every engine it is given (and record which engines it got)."""

    def inject(table, eligible, rng):
        if seen is not None:
            seen.append(sorted(int(u) for u in eligible))
        out = table.copy()
        sel = out["unit"].isin(eligible).to_numpy()
        out.loc[sel, sensor] = out.loc[sel, sensor] + delta
        return out, _truth(eligible, sensor=sensor, strength=delta)

    return inject


# ------------------------------------------------------------------ unchanged behaviour
def test_without_an_injector_nothing_changes(tmp_path):
    raw = _write_raw(tmp_path)
    a = prep.build_node("FD001", _cfg(), raw)
    b = prep.build_node("FD001", _cfg(), raw, injector=None)
    assert a.faults is None and b.faults is None
    assert prep.fingerprint(a) == prep.fingerprint(b)
    assert np.array_equal(a.X_val, b.X_val) and np.array_equal(a.y_train, b.y_train)


# ------------------------------------------------------------------ what the injector sees
def test_the_injector_is_given_exactly_the_training_engines(tmp_path):
    raw = _write_raw(tmp_path)
    seen = []
    node = prep.build_node("FD001", _cfg(), raw, injector=offset_all("sensor_2", 10.0, seen))
    train_units = sorted(int(u) for u in np.unique(node.units_train))
    val_units = {int(u) for u in np.unique(node.units_val)}
    assert len(seen) == 1 and seen[0] == train_units
    assert set(seen[0]).isdisjoint(val_units) and len(val_units) >= 1
    assert list(node.faults.columns) == TRUTH_COLUMNS and set(node.faults["unit"]) == set(train_units)


# ------------------------------------------------------------------ statistics: clean or modified
def test_with_clean_statistics_only_the_training_windows_change(tmp_path):
    raw = _write_raw(tmp_path)
    clean = prep.build_node("FD001", _cfg(), raw)
    bad = prep.build_node("FD001", _cfg(), raw, injector=offset_all("sensor_2", 10.0), fit_stats_on="clean")
    assert np.array_equal(bad.cond_mean, clean.cond_mean) and np.array_equal(bad.cond_std, clean.cond_std)
    for name in ("X_val", "y_val", "y_val_raw", "X_test", "y_test", "y_test_raw", "units_train", "units_val",
                 "y_train", "y_train_raw"):
        assert np.array_equal(getattr(bad, name), getattr(clean, name)), name
    assert bad.X_train.shape == clean.X_train.shape
    # feature 0 is sensor_2 (raised by 10 / std in every training window), feature 1 (sensor_3) is untouched
    assert np.allclose(bad.X_train[:, :, 1], clean.X_train[:, :, 1])
    assert (bad.X_train[:, :, 0] > clean.X_train[:, :, 0] + 3).all()


def test_with_modified_statistics_a_uniform_offset_is_absorbed_in_training_but_shows_in_validation_and_test(tmp_path):
    raw = _write_raw(tmp_path)
    clean = prep.build_node("FD001", _cfg(), raw)
    bad = prep.build_node("FD001", _cfg(), raw, injector=offset_all("sensor_2", 10.0), fit_stats_on="modified")
    assert np.allclose(bad.cond_mean[:, 0], clean.cond_mean[:, 0] + 10.0, atol=1e-6)
    assert np.allclose(bad.cond_std, clean.cond_std, atol=1e-9)
    assert np.allclose(bad.X_train, clean.X_train, atol=1e-4)  # the node normalises its own corrupted data
    assert (bad.X_val[:, :, 0] < clean.X_val[:, :, 0] - 3).all()  # clean validation data now looks 10 / std too low
    assert (bad.X_test[:, :, 0] < clean.X_test[:, :, 0] - 3).all()


def test_an_unknown_fit_stats_option_is_rejected(tmp_path):
    raw = _write_raw(tmp_path)
    with pytest.raises(ValueError, match="fit_stats_on"):
        prep.build_node("FD001", _cfg(), raw, injector=offset_all("sensor_2", 1.0), fit_stats_on="both")


# ------------------------------------------------------------------ labels
def test_label_faults_reach_the_training_targets_only(tmp_path):
    def shift_labels(table, eligible, rng):
        out = table.copy()
        sel = out["unit"].isin(eligible).to_numpy()
        out.loc[sel, "rul"] = out.loc[sel, "rul"] + 20
        return out, _truth(eligible, family="label_shift", sensor="label", strength=20.0)

    raw = _write_raw(tmp_path)
    clean = prep.build_node("FD001", _cfg(), raw)
    bad = prep.build_node("FD001", _cfg(), raw, injector=shift_labels)
    assert np.array_equal(bad.y_train_raw, clean.y_train_raw + 20)
    assert np.array_equal(bad.y_train, np.minimum(clean.y_train_raw + 20, 50).astype(np.float32))
    assert np.array_equal(bad.y_val, clean.y_val) and np.array_equal(bad.y_test, clean.y_test)
    assert np.array_equal(bad.X_train, clean.X_train) and np.array_equal(bad.X_val, clean.X_val)


# ------------------------------------------------------------------ misbehaving injectors
@pytest.mark.parametrize("kind", ["validation", "order", "columns", "truth"])
def test_a_misbehaving_injector_is_rejected(tmp_path, kind):
    raw = _write_raw(tmp_path)
    val_units = prep.split_engines(cmapss.load_split("FD001", "train", raw)["unit"].to_numpy(), 0.2, 0)[1]
    v = int(val_units[0])

    def inject(table, eligible, rng):
        out = table.copy()
        if kind == "validation":
            out.loc[out["unit"] == v, "sensor_2"] += 1.0
        elif kind == "order":
            out = out.iloc[::-1].reset_index(drop=True)
        elif kind == "columns":
            out = out.drop(columns=["rul"])
        return out, _truth([v] if kind == "truth" else eligible)

    with pytest.raises(ValueError):
        prep.build_node("FD001", _cfg(), raw, injector=inject)


# ------------------------------------------------------------------ a real injector
def test_a_real_injector_is_reproducible_and_depends_on_the_inject_seed(tmp_path):
    raw = _write_raw(tmp_path)
    clean = prep.build_node("FD001", _cfg(), raw)
    inj = engine_faults.stuck(["sensor_2", "sensor_3"], share=0.5)
    a = prep.build_node("FD001", _cfg(), raw, injector=inj, inject_seed=3)
    b = prep.build_node("FD001", _cfg(), raw, injector=inj, inject_seed=3)
    assert prep.fingerprint(a) == prep.fingerprint(b) and a.faults.equals(b.faults)
    assert prep.fingerprint(a) != prep.fingerprint(clean)
    assert len(a.faults) == 2 and set(a.faults["family"]) == {"stuck"}
    prints = {prep.fingerprint(prep.build_node("FD001", _cfg(), raw, injector=inj, inject_seed=s)) for s in range(8)}
    assert len(prints) > 1


def test_faults_are_experiment_only_and_not_saved(tmp_path):
    raw = _write_raw(tmp_path)
    node = prep.build_node("FD001", _cfg(), raw, injector=offset_all("sensor_2", 5.0))
    assert node.faults is not None and len(node.faults) > 0
    path = tmp_path / "out" / "FD001.npz"
    prep.save_node(node, path)
    loaded = prep.load_node(path)
    assert loaded.faults is None
    assert np.array_equal(loaded.X_train, node.X_train) and np.array_equal(loaded.y_train, node.y_train)


# ------------------------------------------------------------------ real data (skipped if absent)
REAL = cmapss.DEFAULT_RAW_DIR
needs_data = pytest.mark.skipif(not (REAL / "train_FD001.txt").is_file(), reason="raw C-MAPSS files not present")


@needs_data
def test_real_fd001_forty_percent_of_the_training_engines_corrupted():
    clean = prep.build_node("FD001", prep.PrepConfig(), REAL)
    inj = engine_faults.out_of_range(["sensor_9"], share=0.4, magnitude=12.0)
    bad = prep.build_node("FD001", prep.PrepConfig(), REAL, injector=inj, inject_seed=1, fit_stats_on="clean")
    train_units = set(int(u) for u in np.unique(clean.units_train))
    assert len(bad.faults) == int(round(0.4 * len(train_units)))
    assert set(int(u) for u in bad.faults["unit"]).issubset(train_units)
    assert np.array_equal(bad.X_val, clean.X_val) and np.array_equal(bad.X_test, clean.X_test)
    assert np.array_equal(bad.y_train, clean.y_train) and np.array_equal(bad.y_val, clean.y_val)
    assert not np.array_equal(bad.X_train, clean.X_train)
    assert prep.fingerprint(bad) != prep.fingerprint(clean)
