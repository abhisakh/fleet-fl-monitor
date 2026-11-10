import numpy as np
import pandas as pd
import pytest

from loader import cmapss, prep

SENSORS = cmapss.SENSOR_COLS


# ------------------------------------------------------------------ helpers
def _write_raw(tmp_path, subset="FD001", train_lengths=(8, 9, 10, 7, 12), test_obs=(2, 5, 6), test_rul=(10, 4, 130), two_conditions=True):
    """Tiny C-MAPSS-shaped raw files. Sensor 2 and 3 depend on the operating condition (offset 100)."""
    rng = np.random.default_rng(1)

    def rows(unit, n):
        out = []
        for c in range(1, n + 1):
            cond = (c % 2) if two_conditions else 0
            settings = [10.0 * cond, 0.25 * cond, 100.0]
            sensors = list(rng.normal(0, 1, 21))
            sensors[1] += 100 * cond  # sensor_2
            sensors[2] += 100 * cond  # sensor_3
            out.append([unit, c, *settings, *sensors])
        return out

    def write(path, data):
        path.write_text("\n".join(" ".join(f"{v:g}" if i < 2 else f"{v:.4f}" for i, v in enumerate(r)) for r in data) + "\n")

    train = [r for u, n in enumerate(train_lengths, 1) for r in rows(u, n)]
    test = [r for u, n in enumerate(test_obs, 1) for r in rows(u, n)]
    write(tmp_path / f"train_{subset}.txt", train)
    write(tmp_path / f"test_{subset}.txt", test)
    (tmp_path / f"RUL_{subset}.txt").write_text("\n".join(str(v) for v in test_rul) + "\n")
    return tmp_path


def _cfg(**kw):
    base = dict(features=("sensor_2", "sensor_3"), window=3, rul_cap=50, val_fraction=0.2, seed=0)
    base.update(kw)
    return prep.PrepConfig(**base)


# ------------------------------------------------------------------ 1c: labels
def test_rul_labels_raw_and_capped_on_hand_built_engines():
    df = pd.DataFrame({"unit": [1] * 5 + [2] * 3, "cycle": [1, 2, 3, 4, 5, 1, 2, 3]})
    raw, capped = prep.rul_labels(df, cap=2)
    assert raw.tolist() == [4, 3, 2, 1, 0, 2, 1, 0]
    assert capped.tolist() == [2, 2, 2, 1, 0, 2, 1, 0]


# ------------------------------------------------------------------ 1d: split
def test_split_engines_is_disjoint_complete_and_reproducible():
    units = np.repeat(np.arange(1, 11), 3)
    tr, va = prep.split_engines(units, 0.2, seed=3)
    assert len(va) == 2 and len(tr) == 8
    assert set(tr).isdisjoint(va) and set(tr) | set(va) == set(range(1, 11))
    tr2, va2 = prep.split_engines(units, 0.2, seed=3)
    assert tr.tolist() == tr2.tolist() and va.tolist() == va2.tolist()


# ------------------------------------------------------------------ 1d: normalisation
def test_fit_condition_stats_rejects_constant_feature_and_apply_rejects_unseen_condition():
    values = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [5.0, 5.0, 5.0, 5.0]})
    cond = pd.Series([0, 0, 1, 1])
    with pytest.raises(ValueError, match="constant"):
        prep.fit_condition_stats(values, cond)
    mu, sd = prep.fit_condition_stats(values[["a"]], cond)
    with pytest.raises(ValueError, match="not seen"):
        prep.apply_condition_stats(values[["a"]].iloc[:1], pd.Series([-1]), mu, sd)


def test_per_condition_z_score_has_zero_mean_and_unit_std_in_each_condition():
    values = pd.DataFrame({"a": [1.0, 3.0, 101.0, 103.0]})
    cond = pd.Series([0, 0, 1, 1])
    mu, sd = prep.fit_condition_stats(values, cond)
    z = prep.apply_condition_stats(values, cond, mu, sd)[:, 0]
    assert z[:2].mean() == pytest.approx(0) and z[2:].mean() == pytest.approx(0)
    assert z[:2].std() == pytest.approx(1) and z[2:].std() == pytest.approx(1)


# ------------------------------------------------------------------ 1d: windows
def test_make_windows_shape_order_and_error_for_short_engine():
    values = np.arange(12.0).reshape(6, 2)  # 6 cycles, 2 features
    w = prep.make_windows(values, 3)
    assert w.shape == (4, 3, 2)
    assert w[0].tolist() == values[0:3].tolist() and w[-1].tolist() == values[3:6].tolist()
    assert prep.make_windows(values[:3], 3).shape == (1, 3, 2)
    with pytest.raises(ValueError, match="fewer than the window"):
        prep.make_windows(values[:2], 3)


def test_last_window_pads_short_engines_with_the_first_row():
    values = np.array([[1.0, 10.0], [2.0, 20.0]])
    w, padded = prep.last_window(values, 4)
    assert padded and w.shape == (4, 2)
    assert w.tolist() == [[1, 10], [1, 10], [1, 10], [2, 20]]
    w2, padded2 = prep.last_window(np.arange(10.0).reshape(5, 2), 3)
    assert not padded2 and w2.tolist() == [[4, 5], [6, 7], [8, 9]]


# ------------------------------------------------------------------ 1c-1e end to end on tiny files
def test_build_node_end_to_end_on_tiny_files(tmp_path):
    raw = _write_raw(tmp_path)
    node = prep.build_node("FD001", _cfg(), raw)
    n_tr, n_va = len(np.unique(node.units_train)), len(np.unique(node.units_val))
    assert (n_tr, n_va) == (4, 1)  # 5 training engines, 20% validation
    assert set(node.units_train).isdisjoint(node.units_val)  # split by engine
    # windows per engine = length - window + 1; train + val cover all 5 engines
    lengths = {1: 8, 2: 9, 3: 10, 4: 7, 5: 12}
    for u, n in lengths.items():
        count = int((node.units_train == u).sum() + (node.units_val == u).sum())
        assert count == n - 3 + 1
    assert node.X_train.shape[1:] == (3, 2) and node.X_train.dtype == np.float32
    # labels: RUL at the last cycle of each window, capped at 50 (not reached here)
    first = np.flatnonzero(node.units_train == node.units_train[0])
    n_first = lengths[int(node.units_train[0])]
    assert node.y_train_raw[first].tolist() == list(range(n_first - 3, -1, -1))
    assert node.y_train.max() <= 50 and node.y_train.min() == 0


def test_build_node_test_windows_padding_labels_and_capping(tmp_path):
    raw = _write_raw(tmp_path)
    node = prep.build_node("FD001", _cfg(window=3, rul_cap=50), raw)
    assert node.X_test.shape == (3, 3, 2)
    assert node.units_test.tolist() == [1, 2, 3]
    assert node.n_obs_test.tolist() == [2, 5, 6]
    assert node.padded_test.tolist() == [True, False, False]  # engine 1 has 2 cycles < window 3
    assert node.y_test_raw.tolist() == [10, 4, 130]
    assert node.y_test.tolist() == [10, 4, 50]  # 130 capped at 50
    # padded window repeats the first observed row
    assert np.allclose(node.X_test[0, 0], node.X_test[0, 1])


def test_normalisation_is_fitted_on_train_engines_only_and_per_condition(tmp_path):
    raw = _write_raw(tmp_path)
    node = prep.build_node("FD001", _cfg(), raw)
    # per-condition z-scores: with the +100 offset of condition 1 removed, features have std near 1
    assert node.X_train.std(axis=(0, 1)).max() < 1.6
    assert abs(node.X_train.mean(axis=(0, 1))).max() < 0.5
    # stats ignore validation engines: recompute from the train engines' rows
    train = cmapss.load_split("FD001", "train", raw)
    fit = train[train["unit"].isin(np.unique(node.units_train))]
    cond = (fit["setting_1"] > 5).astype(int)
    mu0 = fit.loc[cond == 0, ["sensor_2", "sensor_3"]].mean().to_numpy()
    assert np.allclose(node.cond_mean[0], mu0)


def test_build_node_is_reproducible_and_save_load_roundtrip(tmp_path):
    raw = _write_raw(tmp_path)
    a = prep.build_node("FD001", _cfg(), raw)
    b = prep.build_node("FD001", _cfg(), raw)
    assert prep.fingerprint(a) == prep.fingerprint(b)
    c = prep.build_node("FD001", _cfg(seed=1), raw)
    assert a.units_val.tolist() != c.units_val.tolist() or prep.fingerprint(a) != prep.fingerprint(c)
    path = tmp_path / "out" / "FD001.npz"
    prep.save_node(a, path)
    d = prep.load_node(path)
    assert d.subset == "FD001" and d.config == a.config
    assert np.array_equal(d.X_train, a.X_train) and np.array_equal(d.y_test, a.y_test)
    assert np.array_equal(d.padded_test, a.padded_test) and d.cond_keys == a.cond_keys


def test_build_node_rejects_rul_file_for_other_engines(tmp_path):
    raw = _write_raw(tmp_path, test_obs=(2, 5, 6), test_rul=(10, 4, 130))
    (raw / "RUL_FD001.txt").write_text("10\n4\n")  # only 2 values for 3 test engines
    with pytest.raises(ValueError):
        prep.build_node("FD001", _cfg(), raw)


# ------------------------------------------------------------------ real data (skipped if absent)
REAL = cmapss.DEFAULT_RAW_DIR
needs_data = pytest.mark.skipif(not (REAL / "train_FD001.txt").is_file(), reason="raw C-MAPSS files not present")

# window 30, cap 125, 14 features, val_fraction 0.2, seed 0
EXPECTED = {  # subset: (train+val windows, test engines, padded test engines)
    "FD001": (17731, 100, 0),
    "FD002": (46219, 259, 6),
    "FD003": (21820, 100, 0),
    "FD004": (54028, 248, 11),
}


@needs_data
@pytest.mark.parametrize("subset", list(EXPECTED))
def test_real_data_counts_match_the_exploration_run(subset):
    windows, test_engines, padded = EXPECTED[subset]
    node = prep.build_node(subset, prep.PrepConfig(), REAL)
    assert len(node.X_train) + len(node.X_val) == windows
    assert len(node.units_test) == test_engines and int(node.padded_test.sum()) == padded
    assert set(node.units_train).isdisjoint(node.units_val)
    assert node.X_train.shape[1:] == (30, 14)
    assert node.y_train.min() == 0 and node.y_train.max() == 125
    assert np.isfinite(node.X_train).all() and np.isfinite(node.X_test).all()
    assert abs(node.X_train.mean(axis=(0, 1))).max() < 0.15  # z-scored on the train rows
