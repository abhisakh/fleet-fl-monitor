import numpy as np
import pytest

torch = pytest.importorskip("torch")

from loader.prep import PrepConfig
from models import train as T
from models.cnn1d import CNN1D, CNNConfig, TARGET_SCALE, build_model, n_parameters


def _toy(n=300, window=6, features=3, seed=0):
    """A learnable task: the target is the mean of feature 0 over the window, mapped to 0..125."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, window, features)).astype(np.float32)
    m = X[:, :, 0].mean(axis=1)
    y = ((m - m.min()) / (m.max() - m.min()) * 125).astype(np.float32)
    return X, y


def _cfg(**kw):
    base = dict(n_features=3, window=6, channels=(8, 8), kernel=3, hidden=16)
    base.update(kw)
    return CNNConfig(**base)


@pytest.fixture
def one_thread():
    """Single CPU thread so that repeated runs are bit-for-bit comparable."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ------------------------------------------------------------------ model
def test_target_scale_equals_the_preparation_rul_cap():
    assert TARGET_SCALE == PrepConfig().rul_cap


def test_forward_shape_and_no_batch_norm():
    model = CNN1D(_cfg())
    out = model(torch.zeros(5, 6, 3))
    assert out.shape == (5,)
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())


def test_parameter_count_matches_hand_calculation():
    # conv1 14*32*5+32 = 2,272; conv2 32*64*5+64 = 10,304; dense 64*30*64+64 = 122,944; output 64+1 = 65
    assert n_parameters(CNN1D()) == 2272 + 10304 + 122944 + 65 == 135_585


def test_build_model_same_seed_gives_equal_weights_and_different_seed_does_not():
    a, b, c = build_model(_cfg(), 3), build_model(_cfg(), 3), build_model(_cfg(), 4)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))


# ------------------------------------------------------------------ metrics and prediction
def test_rmse_and_mae_on_hand_built_arrays():
    assert T.rmse(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == pytest.approx(np.sqrt(2.0))
    assert T.mae(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)


def test_predict_returns_cycles_not_scaled_values():
    model = build_model(_cfg(), 0)
    X = np.random.default_rng(0).normal(size=(4, 6, 3)).astype(np.float32)
    model.eval()
    raw = model(torch.as_tensor(X)).detach().numpy()
    assert np.allclose(T.predict(model, X), raw * TARGET_SCALE, rtol=1e-5)


def test_evaluate_reports_rmse_mae_and_count_consistent_with_predict():
    model = build_model(_cfg(), 0)
    X, y = _toy(n=40)
    res = T.evaluate(model, X, y)
    pred = T.predict(model, X)
    assert res["n"] == 40
    assert res["rmse"] == pytest.approx(T.rmse(pred, y)) and res["mae"] == pytest.approx(T.mae(pred, y))


# ------------------------------------------------------------------ training
def test_fit_beats_the_mean_predictor_on_a_learnable_toy_task():
    X, y = _toy()
    Xt, yt, Xv, yv = X[:200], y[:200], X[200:], y[200:]
    model = build_model(_cfg(), 0)
    hist = T.fit(model, Xt, yt, Xv, yv, T.TrainConfig(epochs=40, batch_size=32, lr=3e-3, patience=0, seed=0))
    baseline = float(np.sqrt(np.mean((yv - yt.mean()) ** 2)))
    assert T.rmse(T.predict(model, Xv), yv) < 0.7 * baseline
    assert hist["train_loss"][-1] < hist["train_loss"][0]


def test_fit_restores_the_best_epoch_and_early_stopping_stops():
    X, y = _toy()
    # validation labels unrelated to the inputs: validation RMSE cannot keep improving,
    # so early stopping must trigger and the best epoch must be restored
    y_val = np.random.default_rng(1).permutation(y[200:])
    model = build_model(_cfg(), 0)
    hist = T.fit(model, X[:200], y[:200], X[200:], y_val, T.TrainConfig(epochs=60, batch_size=32, lr=3e-3, patience=3, seed=0))
    best_recorded = min(hist["val_rmse"])
    assert T.rmse(T.predict(model, X[200:]), y_val) == pytest.approx(best_recorded, rel=1e-4)
    assert hist["val_rmse"][hist["best_epoch"] - 1] == pytest.approx(best_recorded)
    assert hist["stopped_early"] and len(hist["train_loss"]) < 60


def test_fit_without_validation_data_trains_all_epochs():
    X, y = _toy()
    model = build_model(_cfg(), 0)
    hist = T.fit(model, X[:100], y[:100], X[:0], y[:0], T.TrainConfig(epochs=4, batch_size=32, patience=2, seed=0))
    assert len(hist["train_loss"]) == 4 and not hist["stopped_early"]


def test_two_fit_runs_with_the_same_seed_give_equal_training_losses(one_thread):
    X, y = _toy()

    def run(seed):
        model = build_model(_cfg(), seed)
        return T.fit(model, X[:200], y[:200], X[200:], y[200:], T.TrainConfig(epochs=3, batch_size=32, seed=seed, patience=0))

    h1, h2, h3 = run(5), run(5), run(6)
    assert h1["train_loss"] == pytest.approx(h2["train_loss"], rel=1e-6)
    assert h1["train_loss"] != pytest.approx(h3["train_loss"], rel=1e-6)
