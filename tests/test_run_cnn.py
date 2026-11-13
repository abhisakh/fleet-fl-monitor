"""Tests for sub-steps 2b and 2c (local-only and pooled CNN runs), on tiny made-up nodes.

No raw or processed NASA data is needed, so these run in CI. They need torch.
"""

import dataclasses
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baselines import run_cnn, trivial
from loader import cmapss
from loader.prep import NodeData, PrepConfig, save_node
from models.cnn1d import CNNConfig
from models.train import TrainConfig

WINDOW, FEATURES = 6, 3
CCFG = CNNConfig(n_features=FEATURES, window=WINDOW, channels=(4, 4), kernel=3, hidden=8)
TCFG = TrainConfig(epochs=2, batch_size=16, patience=0, seed=0)


def fake_node(subset: str, seed: int, n_train=60, n_val=20, n_test=10) -> NodeData:
    rng = np.random.default_rng(seed)

    def xy(n):
        X = rng.normal(size=(n, WINDOW, FEATURES)).astype(np.float32)
        y = np.clip(60 + 40 * X[:, :, 0].mean(axis=1), 0, 125).astype(np.float32)
        return X, y

    Xtr, ytr = xy(n_train)
    Xva, yva = xy(n_val)
    Xte, yte = xy(n_test)
    return NodeData(
        subset=subset, config=PrepConfig(window=WINDOW),
        X_train=Xtr, y_train=ytr, y_train_raw=ytr, units_train=np.arange(n_train),
        X_val=Xva, y_val=yva, y_val_raw=yva, units_val=np.arange(n_val),
        X_test=Xte, y_test=yte, y_test_raw=yte + 5, units_test=np.arange(1, n_test + 1),
        padded_test=np.zeros(n_test, dtype=bool), n_obs_test=np.full(n_test, 50),
        cond_keys=[0], cond_mean=np.zeros((1, FEATURES)), cond_std=np.ones((1, FEATURES)),
    )


@pytest.fixture
def nodes():
    return {s: fake_node(s, i) for i, s in enumerate(cmapss.SUBSETS)}


@pytest.fixture
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_pool_stacks_training_and_validation_windows(nodes):
    X, y, Xv, yv = run_cnn.pool(list(nodes.values()))
    assert len(X) == len(y) == 4 * 60 and len(Xv) == len(yv) == 4 * 20
    assert X.shape[1:] == (WINDOW, FEATURES)
    # the pooled set is exactly the four nodes, in order
    assert np.array_equal(X[:60], nodes["FD001"].X_train) and np.array_equal(X[-60:], nodes["FD004"].X_train)


def test_cnn_config_for_takes_the_input_shape_from_the_data(nodes):
    cfg = run_cnn.cnn_config_for(nodes)
    assert (cfg.n_features, cfg.window) == (FEATURES, WINDOW)


def test_evaluate_on_node_has_three_views_with_the_right_sizes(nodes):
    from models.cnn1d import build_model

    res = run_cnn.evaluate_on_node(build_model(CCFG, 0), nodes["FD001"])
    assert set(res) == {"val", "val_deg", "val_plateau_share", "test", "test_raw"}
    assert (res["val"]["n"], res["test"]["n"], res["test_raw"]["n"]) == (20, 10, 10)
    # same predictions, labels shifted by 5 cycles: the two test views must differ
    assert res["test"]["rmse"] != res["test_raw"]["rmse"]


def _with_plateau(node: NodeData, n_plateau: int = 5) -> NodeData:
    """Copy of a node whose first `n_plateau` validation windows have true RUL 200 (label capped to 125)
    and whose other windows are well below the cap."""
    y_raw = np.minimum(node.y_val_raw, 100.0)
    y_raw[:n_plateau] = 200.0
    y = np.minimum(y_raw, 125.0)
    return dataclasses.replace(node, y_val=y, y_val_raw=y_raw)


def test_plateau_windows_are_split_out_of_the_validation_numbers(nodes):
    from models.cnn1d import build_model

    res = run_cnn.evaluate_on_node(build_model(CCFG, 0), _with_plateau(nodes["FD001"]))
    assert res["val_plateau_share"] == pytest.approx(5 / 20)
    assert (res["val"]["n"], res["val_deg"]["n"]) == (20, 15)


def test_a_validation_set_entirely_on_the_plateau_gives_nan_not_an_error(nodes):
    from models.cnn1d import build_model

    node = _with_plateau(nodes["FD001"], n_plateau=20)
    res = run_cnn.evaluate_on_node(build_model(CCFG, 0), node)
    assert res["val_plateau_share"] == 1.0 and res["val_deg"]["n"] == 0
    assert np.isnan(res["val_deg"]["rmse"])


def test_validation_table_reports_the_plateau_share(nodes):
    plateau_nodes = {s: _with_plateau(n) for s, n in nodes.items()}
    runs = run_cnn.run_experiment(plateau_nodes, [0], TCFG, CCFG)
    t = run_cnn.validation_table(runs, plateau_nodes)
    assert t["subset"].tolist() == list(nodes) and (t["plateau_share"] == 0.25).all()
    assert {"local_val_all", "local_val_degradation", "pooled_val_all", "pooled_val_degradation"} <= set(t.columns)


def test_run_seed_covers_every_model_on_every_node(nodes):
    r = run_cnn.run_seed(nodes, 0, TCFG, CCFG)
    assert r["seed"] == 0 and list(r["local"]) == list(nodes)
    for s in nodes:
        assert list(r["local"][s]["on"]) == list(nodes)
        assert r["local"][s]["fit"]["epochs_run"] == 2
    assert list(r["centralized"]["on"]) == list(nodes)
    json.dumps(r)  # the whole result must be storable as JSON


def test_same_seed_gives_the_same_numbers_and_another_seed_does_not(nodes, one_thread):
    a = run_cnn.run_seed(nodes, 1, TCFG, CCFG)
    b = run_cnn.run_seed(nodes, 1, TCFG, CCFG)
    c = run_cnn.run_seed(nodes, 2, TCFG, CCFG)
    key = lambda r: r["local"]["FD001"]["on"]["FD001"]["test"]["rmse"]  # noqa: E731
    assert key(a) == pytest.approx(key(b), rel=1e-6)
    assert key(a) != pytest.approx(key(c), rel=1e-6)


def test_tables_have_the_expected_shape(nodes):
    runs = run_cnn.run_experiment(nodes, [0, 1], TCFG, CCFG)
    subsets = list(nodes)
    t = run_cnn.transfer_table(runs, subsets)
    assert list(t.index) == [*subsets, "pooled"] and list(t.columns) == subsets
    assert all("±" in v for v in t.to_numpy().ravel())
    s = run_cnn.summary_table(runs, nodes)
    assert s["subset"].tolist() == subsets
    assert s["trivial_rmse"].iloc[0] == round(trivial.baseline_for_node(nodes["FD001"])["test"]["rmse"], 2)


def test_curve_table_has_one_row_per_epoch_and_one_column_per_model(nodes):
    runs = run_cnn.run_experiment(nodes, [0, 1], TCFG, CCFG)
    c = run_cnn.curve_table(runs, list(nodes))
    assert list(c.columns) == [*nodes, "pooled"] and list(c.index) == [1, 2]
    assert c.notna().all().all()
    expected = np.mean([r["centralized"]["fit"]["val_rmse"][0] for r in runs])
    assert c["pooled"].iloc[0] == pytest.approx(round(float(expected), 2))


def test_main_writes_a_json_file_and_prints_the_tables(nodes, tmp_path, capsys):
    proc = tmp_path / "processed"
    for s, node in nodes.items():
        save_node(node, proc / f"{s}.npz")
    path = run_cnn.main(processed_dir=proc, out_dir=tmp_path / "runs", n_seeds=1, tcfg=TCFG, ccfg=CCFG)
    data = json.loads(path.read_text())
    assert data["seeds"] == [0] and len(data["runs"]) == 1
    assert data["train_config"]["epochs"] == 2 and data["cnn_config"]["n_features"] == FEATURES
    out = capsys.readouterr().out
    assert "local-only vs pooled vs trivial" in out and "Transfer: test RMSE" in out
    assert "Validation RMSE per epoch" in out and "Validation windows: share at the cap" in out
    assert dataclasses.is_dataclass(CCFG)
