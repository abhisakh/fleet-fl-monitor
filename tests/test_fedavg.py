"""Tests for sub-step 3a: the plain-PyTorch FedAvg reference and its runner, on tiny made-up nodes.

No NASA data is needed, so these run in CI. They need torch.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baselines import run_cnn
from federation import fedavg, run_fedavg
from loader import cmapss
from loader.prep import NodeData, PrepConfig, save_node
from models import train as T
from models.cnn1d import CNNConfig, build_model

WINDOW, FEATURES = 6, 3
CCFG = CNNConfig(n_features=FEATURES, window=WINDOW, channels=(4, 4), kernel=3, hidden=8)
TCFG = T.TrainConfig(epochs=2, batch_size=16, patience=0, seed=0)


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
    # different sizes on purpose, so that weighting by size matters
    return {s: fake_node(s, i, n_train=60 + 20 * i) for i, s in enumerate(cmapss.SUBSETS)}


@pytest.fixture
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def assert_same_weights(a, b, rtol=1e-5, atol=1e-6):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)


# ------------------------------------------------------------------ aggregation
def test_weighted_average_on_hand_calculated_numbers():
    a = ([np.array([1.0, 2.0], np.float32), np.array([3.0], np.float32)], 1)
    b = ([np.array([3.0, 4.0], np.float32), np.array([5.0], np.float32)], 3)
    out = fedavg.weighted_average([a, b])
    # weights 1/4 and 3/4: (1*1 + 3*3)/4 = 2.5, (2*1 + 4*3)/4 = 3.5, (3*1 + 5*3)/4 = 4.5
    np.testing.assert_allclose(out[0], [2.5, 3.5])
    np.testing.assert_allclose(out[1], [4.5])
    assert all(o.dtype == np.float32 for o in out)


def test_weighted_average_of_identical_weights_changes_nothing():
    w = [np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)]
    out = fedavg.weighted_average([(w, 5), (w, 7), (w, 11)])
    np.testing.assert_allclose(out[0], w[0], rtol=1e-6)


def test_weighted_average_rejects_empty_input_and_zero_examples():
    w = [np.zeros(2, np.float32)]
    with pytest.raises(ValueError):
        fedavg.weighted_average([])
    with pytest.raises(ValueError):
        fedavg.weighted_average([(w, 0)])


def test_get_and_set_weights_round_trip_and_copy():
    m1, m2 = build_model(CCFG, 0), build_model(CCFG, 1)
    X = np.random.default_rng(0).normal(size=(5, WINDOW, FEATURES)).astype(np.float32)
    assert not np.allclose(T.predict(m1, X), T.predict(m2, X))
    w = fedavg.get_weights(m1)
    fedavg.set_weights(m2, w)
    np.testing.assert_allclose(T.predict(m1, X), T.predict(m2, X), rtol=1e-6)
    w[0][...] = 0.0  # changing the copy must not change the model
    assert not np.allclose(fedavg.get_weights(m1)[0], 0.0)
    with pytest.raises(ValueError):
        fedavg.set_weights(m2, w[:-1])


def test_client_seeds_are_distinct_across_rounds_and_clients():
    seeds = {fedavg.client_seed(0, r, c) for r in range(1, 6) for c in range(4)}
    assert len(seeds) == 20
    assert fedavg.client_seed(0, 1, 0) != fedavg.client_seed(1, 1, 0)


# ------------------------------------------------------------------ one client
def test_local_update_equals_ordinary_local_training(nodes, one_thread):
    node, seed = nodes["FD001"], 123
    model = build_model(CCFG, 0)
    w0 = fedavg.get_weights(model)
    w1, n, loss = fedavg.local_update(model, w0, node, TCFG, 1, seed)
    assert n == len(node.X_train) and np.isfinite(loss)
    ref = build_model(CCFG, 0)
    # fit with no validation windows trains for exactly the given epochs, with the same optimizer
    T.fit(ref, node.X_train, node.y_train, node.X_val[:0], node.y_val[:0], dataclasses.replace(TCFG, epochs=1, seed=seed))
    assert_same_weights(w1, fedavg.get_weights(ref))


def test_fedavg_with_one_client_returns_that_clients_update(nodes, one_thread):
    one = {"FD001": nodes["FD001"]}
    _, w = fedavg.run_fedavg(one, fedavg.FedConfig(rounds=1, local_epochs=1, seed=3), TCFG, CCFG)
    w0 = fedavg.get_weights(build_model(CCFG, 3))
    expect, _, _ = fedavg.local_update(build_model(CCFG, 3), w0, one["FD001"], TCFG, 1, fedavg.client_seed(3, 1, 0))
    assert_same_weights(w, expect)


# ------------------------------------------------------------------ several clients
def test_one_round_is_the_size_weighted_average_of_the_local_updates(nodes, one_thread):
    two = {s: nodes[s] for s in ("FD001", "FD002")}  # 60 and 80 training windows
    w0 = fedavg.get_weights(build_model(CCFG, 5))
    scratch = build_model(CCFG, 5)
    updates = []
    for i, s in enumerate(two):
        w, n, _ = fedavg.local_update(scratch, w0, two[s], TCFG, 1, fedavg.client_seed(5, 1, i))
        updates.append((w, n))
    expect = fedavg.weighted_average(updates)
    _, w = fedavg.run_fedavg(two, fedavg.FedConfig(rounds=1, seed=5), TCFG, CCFG)
    assert_same_weights(w, expect)
    # a plain average of the two updates would give something different
    plain = [(a + b) / 2 for a, b in zip(updates[0][0], updates[1][0])]
    assert any(not np.allclose(e, p, rtol=1e-6, atol=1e-8) for e, p in zip(expect, plain))


def test_zero_local_epochs_leave_the_global_model_unchanged(nodes):
    res, w = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=3, local_epochs=0, seed=1), TCFG, CCFG)
    assert_same_weights(w, fedavg.get_weights(build_model(CCFG, 1)))
    assert len(set(res["val_rmse"])) == 1
    assert res["best_round"] == 1 and res["rounds_run"] == 3 and not res["stopped_early"]


def test_patience_counts_rounds_without_improvement(nodes):
    # with no local training the validation RMSE never improves after round 1
    cfg = dataclasses.replace(TCFG, patience=2)
    res, _ = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=10, local_epochs=0, seed=1), cfg, CCFG)
    assert res["stopped_early"] and res["rounds_run"] == 3 and res["best_round"] == 1


def test_same_seed_gives_the_same_run_and_another_seed_does_not(nodes, one_thread):
    cfg = fedavg.FedConfig(rounds=2, seed=1)
    a, _ = fedavg.run_fedavg(nodes, cfg, TCFG, CCFG)
    b, _ = fedavg.run_fedavg(nodes, cfg, TCFG, CCFG)
    c, _ = fedavg.run_fedavg(nodes, dataclasses.replace(cfg, seed=2), TCFG, CCFG)
    assert a["val_rmse"] == pytest.approx(b["val_rmse"], rel=1e-6)
    assert a["val_rmse"] != pytest.approx(c["val_rmse"], rel=1e-6)


def test_result_covers_every_node_and_is_json(nodes):
    res, _ = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=2, seed=0), TCFG, CCFG)
    assert list(res["on"]) == list(nodes)
    assert set(res["on"]["FD001"]) == {"val", "val_deg", "val_plateau_share", "test", "test_raw"}
    assert res["rounds_run"] == 2 and len(res["train_loss"]) == 2
    json.dumps(res)


# ------------------------------------------------------------------ runner
def _write_processed(nodes, tmp_path):
    proc = tmp_path / "processed"
    for s, node in nodes.items():
        save_node(node, proc / f"{s}.npz")
    return proc


def test_runner_with_and_without_a_baseline_file(nodes, tmp_path, capsys):
    proc = _write_processed(nodes, tmp_path)
    base = run_cnn.main(processed_dir=proc, out_dir=tmp_path / "base", n_seeds=1, tcfg=TCFG, ccfg=CCFG)
    capsys.readouterr()
    fcfg = fedavg.FedConfig(rounds=2)

    path = run_fedavg.main(processed_dir=proc, out_dir=tmp_path / "fed", n_seeds=1, fcfg=fcfg, tcfg=TCFG,
                           ccfg=CCFG, baseline=base)
    out = capsys.readouterr().out
    data = json.loads(path.read_text())
    assert data["seeds"] == [0] and len(data["runs"]) == 1 and data["baseline_file"] is not None
    # the run JSONs are tracked in git, so a stored absolute path would be machine-specific and
    # would leak the local path: only the file name is stored
    assert data["baseline_file"] == Path(base).name and "/" not in data["baseline_file"]
    assert "FedAvg (plain PyTorch reference)" in out
    for col in ("local_rmse", "fedavg_rmse", "pooled_rmse", "fedavg_val_degradation", "Pooled validation RMSE per round"):
        assert col in out

    run_fedavg.main(processed_dir=proc, out_dir=tmp_path / "fed2", n_seeds=1, fcfg=fcfg, tcfg=TCFG, ccfg=CCFG,
                    baseline=tmp_path / "missing.json")
    out2 = capsys.readouterr().out
    assert "fedavg_rmse" in out2 and "pooled_rmse" not in out2 and "not found" in out2


def test_summary_table_columns_are_ordered_trivial_local_fedavg_pooled(nodes):
    base_runs = run_cnn.run_experiment(nodes, [0], TCFG, CCFG)
    fed_runs = fedavg.run_experiment(nodes, [0], fedavg.FedConfig(rounds=2), TCFG, CCFG)
    t = run_fedavg.summary_table(fed_runs, nodes, base_runs)
    cols = list(t.columns)
    assert cols[:5] == ["subset", "trivial_rmse", "local_rmse", "fedavg_rmse", "pooled_rmse"]
    assert t["subset"].tolist() == list(nodes)
    assert run_fedavg.curve_table(fed_runs).shape == (2, 1)
