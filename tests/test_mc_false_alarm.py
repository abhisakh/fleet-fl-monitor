"""Tests for monitor/mc_false_alarm.py and the conformal threshold option of Gate 1. Simulated engines only."""

import numpy as np
import pytest

from loader.extract import extract_from_table
from loader.prep import PrepConfig
from monitor.mc_false_alarm import NOISE_MODELS, SENS, mc_flags, simulate_table, summarize
from monitor.node_gate import GateConfig, _q, fit_gate


def test_conformal_threshold_is_the_order_statistic_and_capped_at_the_maximum():
    v = np.arange(1.0, 11.0)  # 1..10
    assert _q(v, 0.9, 0.0, "conformal") == 10.0  # ceil(11 * 0.9) = 10th smallest
    assert _q(v, 0.5, 0.0, "conformal") == 6.0  # ceil(11 * 0.5) = 6th smallest
    assert _q(np.arange(1.0, 6.0), 0.99, 0.0, "conformal") == 5.0  # rank 6 > n = 5: the maximum
    assert _q(v, 0.9, 0.0, "quantile") == pytest.approx(9.1)  # plain interpolated quantile
    assert _q(np.array([]), 0.9, 7.0, "conformal") == 7.0  # default for no scores


def test_conformal_thresholds_are_never_below_the_quantile_thresholds_and_the_method_is_validated():
    train = simulate_table(60, "gaussian", np.random.default_rng(1))
    ex = extract_from_table("MC", train, PrepConfig(val_fraction=0.2, seed=0))
    q = fit_gate(ex.clean, ex.calib_units, ex.features, GateConfig(crossfit_all=False, threshold="quantile"))
    c = fit_gate(ex.clean, ex.calib_units, ex.features, GateConfig(crossfit_all=False, threshold="conformal"))
    assert c.thr1 >= q.thr1 and c.thr3 >= q.thr3 and c.thr4 >= q.thr4
    with pytest.raises(ValueError, match="threshold"):
        fit_gate(ex.clean, ex.calib_units, ex.features, GateConfig(threshold="bogus"))


def test_every_noise_model_gives_a_finite_table_with_the_expected_columns():
    for noise in NOISE_MODELS:
        t = simulate_table(6, noise, np.random.default_rng(0))
        assert {"unit", "cycle", "setting_1", "setting_2", "setting_3", *SENS}.issubset(t.columns)
        assert np.isfinite(t[SENS].to_numpy()).all() and t["unit"].nunique() == 6
    with pytest.raises(ValueError):
        simulate_table(3, "bogus", np.random.default_rng(0))


def test_quantised_sensors_have_ties_and_gaussian_sensors_do_not():
    def tie_share(noise, col):
        t = simulate_table(10, noise, np.random.default_rng(2))
        return float((t.groupby("unit")[col].diff() == 0).mean())

    assert tie_share("quantised_one", SENS[0]) > 0.1
    assert tie_share("gaussian", SENS[0]) == 0.0
    assert tie_share("quantised_one", SENS[-1]) == 0.0  # only the first four sensors are rounded


def test_mc_flags_cover_every_scored_engine_and_summarize_has_its_columns():
    fl = mc_flags("gaussian", n_cal=40, n_score=40, reps=2, seed=0)
    assert len(fl) == 80
    s = summarize(fl)
    assert s["engines"] == 80 and 0.0 <= s["hard"] <= 1.0 and s["ci95_low"] <= s["hard"] <= s["ci95_high"]
    assert {"R1", "R2", "R3", "review"}.issubset(s)


def test_conformal_threshold_lowers_false_flags_with_a_small_calibration_set():
    # Simulation result (design.md section 11): with 80 calibration engines the plain quantile flags about 6 percent
    # of clean Gaussian engines hard, the conformal order statistic about 3 percent.
    q = summarize(mc_flags("gaussian", 80, 200, 2, 0, GateConfig(crossfit_all=False, threshold="quantile")))
    c = summarize(mc_flags("gaussian", 80, 200, 2, 0, GateConfig(crossfit_all=False, threshold="conformal")))
    assert c["hard"] <= q["hard"]


def test_replicate_spread_is_reported_and_the_cross_fitted_gate_can_be_selected(capsys):
    from monitor.mc_false_alarm import main

    fl = mc_flags("gaussian", n_cal=40, n_score=40, reps=2, seed=0)
    s = summarize(fl)
    assert set(fl["rep"]) == {0, 1} and s["rep_min"] <= s["hard"] <= s["rep_max"]
    table = main(n_cal=40, n_score=40, reps=2, models=("gaussian",), thresholds=("conformal",), crossfit_all=True)
    out = capsys.readouterr().out
    assert "gate v2 (crossfit_all=True)" in out and {"rep_min", "rep_max"}.issubset(table.columns)
