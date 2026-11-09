import numpy as np
import pandas as pd
import pytest

from loader import explore


def _frame(units, cycles, s1, s2=None, s3=None):
    n = len(units)
    return pd.DataFrame(
        {
            "unit": units,
            "cycle": cycles,
            "setting_1": s1,
            "setting_2": s2 if s2 is not None else [0.0] * n,
            "setting_3": s3 if s3 is not None else [100.0] * n,
        }
    )


def test_condition_ids_ignore_small_noise_and_flag_unseen_conditions():
    train = _frame([1, 1, 1, 1], [1, 2, 3, 4], [34.9983, 41.9982, 35.0012, 42.0007], [0.84, 0.84, 0.8401, 0.8399])
    other = _frame([1, 1], [1, 2], [35.001, 10.0], [0.84, 0.25])  # 2nd row: unseen condition
    tr_ids, ot_ids = explore.condition_ids(train, other)
    assert tr_ids.nunique() == 2
    assert tr_ids.iloc[0] == tr_ids.iloc[2] and tr_ids.iloc[1] == tr_ids.iloc[3]
    assert ot_ids.iloc[0] == tr_ids.iloc[0]
    assert ot_ids.iloc[1] == -1


def test_regime_switch_rate_counts_changes_per_engine():
    df = _frame([1, 1, 1, 1, 1, 2, 2, 2], [1, 2, 3, 4, 5, 1, 2, 3], [0.0] * 8)
    cond = pd.Series([0, 0, 1, 1, 0, 3, 3, 3], index=df.index)
    rate = explore.regime_switch_rate(df, cond)
    assert rate.loc[1] == pytest.approx(2 / 4)
    assert rate.loc[2] == 0.0


def test_add_rul_and_cap_on_hand_built_engine():
    df = pd.DataFrame({"unit": [1] * 5 + [2] * 3, "cycle": [1, 2, 3, 4, 5, 1, 2, 3]})
    out = explore.add_rul(df, cap=2)
    assert out.loc[out["unit"] == 1, "rul"].tolist() == [4, 3, 2, 1, 0]
    assert out.loc[out["unit"] == 1, "rul_capped"].tolist() == [2, 2, 2, 1, 0]
    assert out.loc[out["unit"] == 2, "rul"].tolist() == [2, 1, 0]
    assert "rul" not in df.columns  # input is not modified


def test_condition_normalisation_gives_zero_mean_per_condition_and_flags_unknown():
    train = pd.DataFrame({"a": [1.0, 3.0, 101.0, 103.0]})
    cond = pd.Series([0, 0, 1, 1])
    mu, sd = explore.fit_condition_stats(train, cond, ["a"])
    out = explore.apply_condition_stats(train, cond, ["a"], mu, sd)
    assert out["a"].groupby(cond.to_numpy()).mean().abs().max() < 1e-12
    assert out["a"].groupby(cond.to_numpy()).std(ddof=0).tolist() == pytest.approx([1.0, 1.0])
    unseen = explore.apply_condition_stats(pd.DataFrame({"a": [5.0]}), pd.Series([-1]), ["a"], mu, sd)
    assert unseen["a"].isna().all()


def test_ks_statistic_bounds():
    x = np.arange(100.0)
    assert explore.ks_statistic(x, x) == 0.0
    assert explore.ks_statistic(x, x + 1000) == 1.0
    assert np.isnan(explore.ks_statistic(x, np.array([])))


def test_windows_per_engine_never_negative():
    lengths = pd.Series([5, 3, 10], index=[1, 2, 3])
    w = explore.windows_per_engine(lengths, 4)
    assert w.tolist() == [2, 0, 7]


def test_sensor_rul_spearman_sign_and_constant_column():
    rul = pd.Series([4.0, 3, 2, 1, 0])
    norm = pd.DataFrame({"up": [0.0, 1, 2, 3, 4], "down": [4.0, 3, 2, 1, 0], "flat": [1.0] * 5})
    r = explore.sensor_rul_spearman(norm, rul)
    assert r["up"] == pytest.approx(-1.0)
    assert r["down"] == pytest.approx(1.0)
    assert np.isnan(r["flat"])


def test_pick_units_is_deterministic_evenly_spread_and_handles_small_sets():
    units = pd.Series(np.repeat(np.arange(1, 101), 3))
    picked = explore.pick_units(units, k=5)
    assert picked == explore.pick_units(units, k=5)
    assert picked[0] == 1 and picked[-1] == 100 and len(picked) == 5
    assert explore.pick_units(pd.Series([3, 3, 7]), k=5) == [3, 7]


def test_band_stats_drops_cycles_with_too_few_engines():
    # cycle 1 and 2 have 4 engines, cycle 3 has only 2 engines
    x = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3])
    y = np.array([0.0, 1, 2, 3, 0, 1, 2, 3, 5, 7])
    q = explore.band_stats(x, y, min_engines=3)
    assert q.index.tolist() == [1, 2]
    assert q.loc[1, 0.5] == pytest.approx(1.5)


def test_engine_trend_and_counts_on_hand_built_engines():
    # n=2: engine 1 rises by 3, engine 2 falls by 3, engine 3 is flat, engine 4 is too short (3 < 2n)
    a1 = [0.0] * 8 + [3.0, 3.0]
    a2 = [0.0] * 8 + [-3.0, -3.0]
    a3 = [0.0] * 10
    a4 = [5.0, 5.0, 5.0]
    unit = pd.Series([1] * 10 + [2] * 10 + [3] * 10 + [4] * 3)
    cycle = pd.Series(list(range(1, 11)) * 3 + [1, 2, 3])
    norm = pd.DataFrame({"a": a1 + a2 + a3 + a4})
    delta = explore.engine_trend(norm, unit, cycle, n=2)
    assert delta.index.tolist() == [1, 2, 3]
    assert delta["a"].tolist() == [3.0, -3.0, 0.0]
    counts = explore.trend_counts(delta, threshold=0.5)
    assert counts.loc["a"].tolist() == [1, 1, 1]
