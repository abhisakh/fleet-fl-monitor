"""Tests for the metrics (including the NASA score) and the trivial baseline (sub-step 2a).

Everything except the last two tests needs neither torch nor the processed data (runs in CI).
"""

import math

import numpy as np
import pytest

from baselines import trivial
from loader.prep import DEFAULT_PROCESSED_DIR, load_node
from models import metrics as M

E_MINUS_1 = math.e - 1.0


# ------------------------------------------------------------------ NASA score
def test_nasa_score_on_hand_calculated_errors():
    # d = pred - true: -13 -> exp(1) - 1 ; +10 -> exp(1) - 1 ; 0 -> 0
    s = M.nasa_score(np.array([87.0, 110.0, 100.0]), np.array([100.0, 100.0, 100.0]))
    assert s == pytest.approx(2 * E_MINUS_1)


def test_nasa_score_is_zero_for_perfect_predictions():
    y = np.array([5.0, 50.0, 120.0])
    assert M.nasa_score(y, y) == 0.0


def test_late_prediction_costs_more_than_equally_early_prediction():
    late = M.nasa_score(np.array([110.0]), np.array([100.0]))  # d = +10
    early = M.nasa_score(np.array([90.0]), np.array([100.0]))  # d = -10
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late == pytest.approx(E_MINUS_1)
    assert late > early


def test_nasa_score_mean_is_the_sum_divided_by_the_number_of_samples():
    pred, true = np.array([87.0, 110.0, 100.0, 100.0]), np.array([100.0] * 4)
    assert M.nasa_score_mean(pred, true) == pytest.approx(M.nasa_score(pred, true) / 4)
    assert math.isnan(M.nasa_score_mean(np.zeros(0), np.zeros(0)))


def test_summarize_has_all_metrics():
    r = M.summarize(np.array([1.0, 3.0]), np.array([1.0, 1.0]))
    assert set(r) == {"rmse", "mae", "score", "score_mean", "score_median", "n"}
    assert r["rmse"] == pytest.approx(math.sqrt(2.0)) and r["mae"] == pytest.approx(1.0) and r["n"] == 2


def test_nasa_score_median_ignores_a_single_huge_error():
    true = np.array([100.0, 100.0, 100.0])
    pred = np.array([100.0, 101.0, 300.0])  # d = 0, +1, +200
    # terms: 0, exp(0.1) - 1, exp(20) - 1 (about 4.85e8); the median is the middle term
    assert M.nasa_score_median(pred, true) == pytest.approx(math.exp(0.1) - 1)
    assert M.nasa_score_mean(pred, true) > 1e8
    assert math.isnan(M.nasa_score_median(np.zeros(0), np.zeros(0)))


def test_nasa_score_median_on_hand_calculated_errors():
    pred, true = np.array([87.0, 110.0, 100.0]), np.array([100.0] * 3)  # terms: e-1, e-1, 0
    assert M.nasa_score_median(pred, true) == pytest.approx(E_MINUS_1)


# ------------------------------------------------------------------ trivial baseline
def test_mean_rul_baseline_on_hand_built_arrays():
    res = trivial.mean_rul_baseline(
        np.array([10.0, 20.0, 30.0]),  # mean 20
        {"same": np.array([20.0, 20.0, 20.0]), "spread": np.array([10.0, 30.0])},
    )
    assert res["constant"] == 20.0
    assert res["same"]["rmse"] == 0.0 and res["same"]["score"] == 0.0
    assert res["spread"]["rmse"] == pytest.approx(10.0) and res["spread"]["mae"] == pytest.approx(10.0)
    # predictions 20 against true 10 (d = +10) and 30 (d = -10)
    assert res["spread"]["score"] == pytest.approx(E_MINUS_1 + (math.exp(10 / 13) - 1))
    assert res["spread"]["n"] == 2


def test_evaluate_in_train_reports_the_score_too():
    torch = pytest.importorskip("torch")  # noqa: F841
    from models import train as T
    from models.cnn1d import CNNConfig, build_model

    model = build_model(CNNConfig(n_features=3, window=6, channels=(8, 8), kernel=3, hidden=16), 0)
    X = np.random.default_rng(0).normal(size=(10, 6, 3)).astype(np.float32)
    y = np.linspace(5, 120, 10).astype(np.float32)
    res = T.evaluate(model, X, y)
    assert set(res) == {"rmse", "mae", "score", "score_mean", "score_median", "n"}
    pred = T.predict(model, X)
    assert res["score"] == pytest.approx(M.nasa_score(pred, y))


# ------------------------------------------------------------------ real processed data
needs_processed = pytest.mark.skipif(
    not (DEFAULT_PROCESSED_DIR / "FD001.npz").is_file(), reason="data/processed/ not built (run loader.prep)"
)


@needs_processed
def test_baseline_on_the_real_fd001_node_matches_a_direct_calculation():
    node = load_node(DEFAULT_PROCESSED_DIR / "FD001.npz")
    res = trivial.baseline_for_node(node)
    c = float(node.y_train.mean())
    assert res["constant"] == pytest.approx(c)
    assert res["val"]["rmse"] == pytest.approx(float(np.sqrt(np.mean((node.y_val - c) ** 2))))
    assert res["test"]["n"] == 100 and res["test_raw"]["n"] == 100
    # a constant cannot be better than the spread of the labels allows
    assert res["val"]["rmse"] > 10.0


@needs_processed
def test_baseline_table_has_one_row_per_subset():
    from loader import cmapss

    results = [trivial.baseline_for_node(load_node(DEFAULT_PROCESSED_DIR / f"{s}.npz")) for s in cmapss.SUBSETS]
    t = trivial.table(results)
    assert t["subset"].tolist() == list(cmapss.SUBSETS)
    assert (t["val_rmse"] > 0).all()
