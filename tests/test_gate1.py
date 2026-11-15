"""Tests for the Gate 1 chain: raw extraction point, engine-level injectors, node gate. Synthetic engines, no NASA files."""

import numpy as np
import pandas as pd
import pytest

from faults import engine_faults as ef
from loader.extract import TRUTH_COLUMNS, extract_from_table
from loader.prep import PrepConfig
from monitor.node_gate import (
    GateConfig,
    detection_table,
    early_life_ks,
    false_flag_rates,
    fit_gate,
    flag_engines,
    longest_equal_run,
    node_report,
)
from monitor.gate1_check import (
    false_flag_summary,
    mds_table,
    minimum_detectable_strength,
    wilson_interval,
)

SENS = list(PrepConfig().features)
CFG = PrepConfig(val_fraction=0.4)  # 40 percent score engines, so a clean false-flag rate can be read


def toy_train(n_units=60, seed=0):
    """Raw-looking C-MAPSS table: 2 operating conditions that change every cycle, one hidden health state
    that moves all sensors, independent noise per sensor."""
    rng = np.random.default_rng(seed)
    frames = []
    for u in range(1, n_units + 1):
        t = int(rng.integers(90, 130))
        cyc = np.arange(1, t + 1)
        cond = rng.integers(0, 2, size=t)
        h = (cyc / t) ** 2 * rng.uniform(0.8, 1.2)
        d = {"unit": u, "cycle": cyc,
             "setting_1": 10.0 * cond + rng.normal(0, 0.01, t),
             "setting_2": 0.25 * cond + rng.normal(0, 0.001, t),
             "setting_3": 100.0 + rng.normal(0, 0.01, t)}
        for i, s in enumerate(SENS):
            d[s] = 5.0 * i + 7.0 * cond + 2.0 * h + rng.normal(0, 1.0, t)
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True)


def toy_ex(injector=None, seed=0, n_units=60):
    return extract_from_table("TOY", toy_train(n_units), CFG, injector, seed)


# ------------------------------------------------------------------ extraction point
def test_extraction_splits_engines_and_keeps_labels_consistent():
    ex = toy_ex()
    assert set(ex.calib_units).isdisjoint(set(ex.score_units))
    assert len(ex.calib_units) + len(ex.score_units) == 60
    assert ex.table.equals(ex.clean) and ex.truth.empty
    assert (ex.clean["condition"] >= 0).all() and ex.clean["condition"].nunique() == 2
    assert ex.clean.groupby("unit")["rul"].last().eq(0).all()


def test_injector_may_not_change_calibration_engines():
    def bad(table, eligible, rng):
        out = table.copy()
        out["sensor_2"] = out["sensor_2"] + 1.0
        return out, pd.DataFrame(columns=TRUTH_COLUMNS)

    with pytest.raises(ValueError, match="calibration"):
        toy_ex(bad)


def test_injector_may_not_reorder_or_drop_rows():
    def drop(table, eligible, rng):
        return table.iloc[:-1].copy(), pd.DataFrame(columns=TRUTH_COLUMNS)

    with pytest.raises(ValueError):
        toy_ex(drop)


# ------------------------------------------------------------------ injectors
def test_stuck_freezes_one_sensor_only_on_chosen_score_engines():
    ex = toy_ex(ef.stuck(["sensor_2"], share=0.5, start_frac=0.5))
    assert len(ex.truth) > 0 and set(ex.truth["unit"]).issubset(set(ex.score_units))
    for _, t in ex.truth.iterrows():
        g = ex.table[(ex.table["unit"] == t["unit"]) & (ex.table["cycle"] >= t["start_cycle"])]
        assert g["sensor_2"].nunique() == 1
    other = ~ex.clean["unit"].isin(ex.truth["unit"])
    assert ex.table.loc[other].equals(ex.clean.loc[other])  # nothing else changed


def test_injection_is_reproducible_from_the_seed_and_changes_with_it():
    a = toy_ex(ef.jump(SENS, 0.5, 8.0), seed=1)
    b = toy_ex(ef.jump(SENS, 0.5, 8.0), seed=1)
    c = toy_ex(ef.jump(SENS, 0.5, 8.0), seed=2)
    assert a.table.equals(b.table) and a.truth.equals(b.truth)
    assert not a.table.equals(c.table)


def test_label_shift_moves_the_last_label_away_from_zero():
    ex = toy_ex(ef.label_noise(share=0.5, magnitude=7, mode="shift"))
    assert set(ex.truth["family"]) == {"label_shift"}
    for u in ex.truth["unit"]:
        assert abs(int(ex.table[ex.table["unit"] == u]["rul"].iloc[-1])) == 7


def test_label_noise_mode_must_be_known():
    with pytest.raises(ValueError):
        ef.label_noise(mode="bogus")


def test_compose_reports_both_families():
    ex = toy_ex(ef.compose(ef.stuck(SENS, 0.3), ef.label_noise(0.3, 5.0, "shift")))
    assert set(ex.truth["family"]) == {"stuck", "label_shift"}


def test_integer_valued_sensor_columns_are_handled():
    """Raw C-MAPSS has integer-valued sensors (for example sensor_17); every injector must work on them."""
    train = toy_train()
    train["sensor_17"] = np.rint(train["sensor_17"]).astype("int64")
    for injector in (
        ef.stuck(["sensor_17"], 1.0),
        ef.jump(["sensor_17"], 1.0, 8.0),
        ef.out_of_range(["sensor_17"], 1.0, 10.0, 15),
        ef.offset_step(["sensor_17"], 1.0, 2.0),
        ef.gain_error(["sensor_17"], 1.0, 1.3),
    ):
        ex = extract_from_table("TOY", train, CFG, injector, 0)
        assert ex.table["sensor_17"].dtype == np.float64
        assert not ex.truth.empty


# ------------------------------------------------------------------ gate
def test_longest_equal_run_by_hand():
    x = np.array([[1, 5], [1, 5], [1, 5], [2, 5], [2, 6], [3, 7]], dtype=float)
    assert list(longest_equal_run(x)) == [3, 4]


def test_fit_gate_needs_enough_calibration_engines():
    ex = extract_from_table("TOY", toy_train(10), PrepConfig(), None, 0)  # 8 calibration engines
    with pytest.raises(ValueError):
        fit_gate(ex.clean, ex.calib_units, ex.features, GateConfig(folds=5))


def test_clean_engines_are_rarely_flagged_hard():
    ex = toy_ex()
    model = fit_gate(ex.clean, ex.calib_units, ex.features)
    assert model.stuck_len.min() >= GateConfig().min_stuck
    rates = false_flag_rates(flag_engines(model, ex.table, ex.score_units))
    assert rates["n"] == len(ex.score_units)
    assert rates["hard"] <= 0.2


@pytest.mark.parametrize(
    "injector",
    [
        ef.stuck(SENS, 1.0, 0.5),
        ef.jump(SENS, 1.0, 20.0),
        ef.out_of_range(SENS, 1.0, 15.0, 20),
        ef.label_noise(1.0, 10.0, "shift"),
    ],
)
def test_gross_faults_are_flagged_hard(injector):
    model_ex = toy_ex()
    model = fit_gate(model_ex.clean, model_ex.calib_units, model_ex.features)
    ex = toy_ex(injector)
    det = detection_table(flag_engines(model, ex.table, ex.score_units), ex.truth)
    assert len(det) == 1 and det.iloc[0]["n"] == len(ex.score_units)
    assert det.iloc[0]["hard"] >= 0.9


def test_heldout_families_run_and_give_valid_rates():
    model_ex = toy_ex()
    model = fit_gate(model_ex.clean, model_ex.calib_units, model_ex.features)
    for injector in (ef.offset_step(SENS, 1.0, 2.0), ef.gain_error(SENS, 1.0, 1.3)):
        ex = toy_ex(injector)
        det = detection_table(flag_engines(model, ex.table, ex.score_units), ex.truth)
        assert 0.0 <= det.iloc[0]["missed"] <= 1.0
        assert det.iloc[0][["hard", "review_only", "missed"]].sum() == pytest.approx(1.0)


def test_node_report_and_drift_summary():
    ex = toy_ex()
    model = fit_gate(ex.clean, ex.calib_units, ex.features)
    flags = flag_engines(model, ex.table, ex.score_units)
    rep = node_report(flags)
    assert rep["engines"] == len(ex.score_units) and rep["hard"] + rep["review"] <= rep["engines"]
    assert set(rep["by_rule"]) == {"R1", "R2", "R3", "R4", "R5", "R6", "R7"}
    ks = early_life_ks(model, ex.table, ex.score_units)
    assert list(ks.index) == SENS and ((ks >= 0) & (ks <= 1)).all()


# ------------------------------------------------------------------ v2 cross-fitting and reporting helpers
def test_crossfit_option_keeps_detection_and_clean_behaviour():
    ex = toy_ex()
    exi = toy_ex(ef.jump(SENS, 1.0, 20.0))
    for crossfit in (False, True):
        model = fit_gate(ex.clean, ex.calib_units, ex.features, GateConfig(crossfit_all=crossfit))
        assert np.isfinite(model.thr1) and np.isfinite(model.thr3) and np.isfinite(model.thr4)
        det = detection_table(flag_engines(model, exi.table, exi.score_units), exi.truth)
        assert det.iloc[0]["hard"] >= 0.9
        assert false_flag_rates(flag_engines(model, ex.table, ex.score_units))["hard"] <= 0.2


def test_fit_gate_is_deterministic():
    ex = toy_ex()
    a = fit_gate(ex.clean, ex.calib_units, ex.features)
    b = fit_gate(ex.clean, ex.calib_units, ex.features)
    assert (a.thr1, a.thr3, a.thr4, a.thr5) == (b.thr1, b.thr3, b.thr4, b.thr5)
    assert np.array_equal(a.stuck_len, b.stuck_len)


def test_wilson_interval_by_hand():
    lo, hi = wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson_interval(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-9) and lo == pytest.approx(0.7225, abs=1e-3)
    lo, hi = wilson_interval(4, 100)
    assert 0.01 < lo < 0.02 and 0.09 < hi < 0.11
    assert all(np.isnan(v) for v in wilson_interval(0, 0))


def test_minimum_detectable_strength():
    assert minimum_detectable_strength([5, 8, 12], [0.5, 0.9, 1.0]) == 8.0
    assert minimum_detectable_strength([5, 8, 12], [0.5, 0.6, 0.7]) is None
    assert minimum_detectable_strength([12, 5, 8], [1.0, 0.95, 0.5]) == 5.0  # order does not matter


def test_false_flag_summary_and_mds_table():
    flags = pd.DataFrame({"unit": [1, 2, 3, 4], "flag": ["hard", "ok", "review", "hard"]})
    s = false_flag_summary(flags)
    assert s["engines"] == 4 and s["hard"] == 2 and s["hard_rate"] == 0.5 and s["review_rate"] == 0.25
    assert s["distinct_hard"] == 2 and s["ci95_low"] < 0.5 < s["ci95_high"]
    idx = pd.MultiIndex.from_tuples(
        [("gross", "jump", 5.0), ("gross", "jump", 12.0), ("gross", "stuck", 0.5)],
        names=["kind", "family", "strength"],
    )
    hard = pd.DataFrame({"FD001": [0.5, 1.0, 1.0], "FD002": [0.2, 0.6, 1.0]}, index=idx)
    t = mds_table(hard)
    assert list(t.index) == ["jump"]  # stuck has one strength only
    assert t.loc["jump", "FD001"] == 12.0 and pd.isna(t.loc["jump", "FD002"])


def test_gate1_check_main_runs_end_to_end_on_toy_data():
    import contextlib
    import io

    from monitor import gate1_check

    train = toy_train(80, seed=3)

    def fake_extract(subset, cfg, raw_dir, injector=None, seed=0):
        return extract_from_table(subset, train, cfg, injector, seed)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gate1_check.main(subsets=("TOY",), first_split=5, n_splits=1, share=0.3, extract=fake_extract)
    out = buf.getvalue()
    assert "Clean engines flagged hard" in out and "minimum detectable strength" in out
    assert "Gate v1" in out and "Gate v2" in out
