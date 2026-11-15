"""Tests for federation/run_iid_control.py (IID control). Tiny made-up nodes; no NASA data needed."""

import dataclasses
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from federation import fedavg  # noqa: E402
from federation.run_iid_control import (  # noqa: E402
    _UNIT_STRIDE,
    make_iid_clients,
    overall_rmse,
    pair_cosine_by_round,
    settings_mismatches,
)
from loader.prep import NodeData, PrepConfig  # noqa: E402
from models import train as T  # noqa: E402
from models.cnn1d import CNNConfig  # noqa: E402

WINDOW, N_FEAT = 5, 3


def _toy_node(subset, n_tr, n_va, n_te, seed):
    rng = np.random.default_rng(seed)

    def units(n_eng, first=1):
        counts = rng.integers(5, 13, size=n_eng)  # windows per engine
        return np.repeat(np.arange(first, first + n_eng), counts)

    def xy(n):
        x = rng.normal(size=(n, WINDOW, N_FEAT)).astype(np.float32)
        y_raw = rng.uniform(0, 200, size=n).astype(np.float32)
        return x, np.minimum(y_raw, 125).astype(np.float32), y_raw

    # As in the real data, validation engines are OTHER engines than the training ones (the processed
    # files split each subset's training engines by engine), so they get their own unit numbers.
    utr, uva = units(n_tr), units(n_va, first=n_tr + 1)
    ute = np.arange(1, n_te + 1)
    xtr, ytr, ytr_raw = xy(len(utr))
    xva, yva, yva_raw = xy(len(uva))
    xte, yte, yte_raw = xy(n_te)
    cfg = PrepConfig(window=WINDOW, features=tuple(f"sensor_{i}" for i in range(N_FEAT)))
    return NodeData(
        subset=subset, config=cfg,
        X_train=xtr, y_train=ytr, y_train_raw=ytr_raw, units_train=utr,
        X_val=xva, y_val=yva, y_val_raw=yva_raw, units_val=uva,
        X_test=xte, y_test=yte, y_test_raw=yte_raw, units_test=ute,
        padded_test=np.zeros(n_te, dtype=bool), n_obs_test=np.full(n_te, 30),
        cond_keys=[0], cond_mean=np.zeros((1, N_FEAT)), cond_std=np.ones((1, N_FEAT)),
    )


def _toy_nodes():
    # unequal sizes on purpose (training engines 20 / 55 / 25 / 60)
    return {
        "A": _toy_node("A", 20, 5, 12, 1),
        "B": _toy_node("B", 55, 14, 30, 2),
        "C": _toy_node("C", 25, 6, 14, 3),
        "D": _toy_node("D", 60, 15, 28, 4),
    }


def _engine_ids(node_or_client, split, source=None):
    units = getattr(node_or_client, f"units_{split}")
    off = 0 if source is None else source * _UNIT_STRIDE
    return {int(u) + off for u in np.unique(units)}


def test_unequal_client_weights_are_kept():
    nodes = _toy_nodes()
    clients, info = make_iid_clients(nodes, seed=0)
    n = np.array([len(x.X_train) for x in nodes.values()], dtype=float)
    target = n / n.sum()
    actual = np.array([len(c.X_train) for c in clients.values()], dtype=float)
    actual /= actual.sum()
    assert np.max(np.abs(actual - target)) < 0.02  # less than about one engine of difference
    assert not np.allclose(actual, 0.25, atol=0.03)  # not four equal splits
    assert [r["share_target"] for r in info["clients"]] == [round(float(t), 3) for t in target]


def test_split_is_by_whole_engines_and_complete():
    nodes = _toy_nodes()
    clients, _ = make_iid_clients(nodes, seed=3)
    for split in ("train", "val", "test"):
        original = set()
        for s, node in enumerate(nodes.values()):
            original |= _engine_ids(node, split, source=s)
        per_client = [_engine_ids(c, split) for c in clients.values()]
        union = set().union(*per_client)
        assert union == original  # every engine is used
        assert sum(len(p) for p in per_client) == len(original)  # and by exactly one client


def test_all_windows_of_an_engine_stay_together():
    nodes = _toy_nodes()
    clients, _ = make_iid_clients(nodes, seed=5)
    original = {}
    for s, node in enumerate(nodes.values()):
        u, c = np.unique(node.units_train, return_counts=True)
        original.update({int(a) + s * _UNIT_STRIDE: int(b) for a, b in zip(u, c)})
    seen = {}
    for c in clients.values():
        u, cnt = np.unique(c.units_train, return_counts=True)
        for a, b in zip(u, cnt):
            assert int(a) not in seen  # the engine is in one client only
            seen[int(a)] = int(b)
    assert seen == original  # with all of its windows


def test_no_engine_in_both_training_and_validation():
    nodes = _toy_nodes()
    # precondition: the made-up nodes themselves keep training and validation engines apart, as the real data does
    for s, node in enumerate(nodes.values()):
        assert _engine_ids(node, "train", source=s).isdisjoint(_engine_ids(node, "val", source=s))
    clients, _ = make_iid_clients(nodes, seed=7)
    train_ids = set().union(*[_engine_ids(c, "train") for c in clients.values()])
    val_ids = set().union(*[_engine_ids(c, "val") for c in clients.values()])
    assert train_ids.isdisjoint(val_ids)


def test_every_client_mixes_all_source_subsets():
    nodes = _toy_nodes()
    clients, info = make_iid_clients(nodes, seed=0)
    for row in info["clients"]:
        shares = [row[f"train_from_{s}"] for s in nodes]
        assert min(shares) > 0.0  # no client is a copy of one subset


def test_split_is_reproducible_and_depends_on_the_seed():
    nodes = _toy_nodes()
    a, _ = make_iid_clients(nodes, seed=0)
    b, _ = make_iid_clients(nodes, seed=0)
    c, _ = make_iid_clients(nodes, seed=1)
    assert all(np.array_equal(a[k].units_train, b[k].units_train) for k in a)
    assert any(not np.array_equal(a[k].units_train, c[k].units_train) for k in a)


def test_wrong_number_of_names_raises():
    nodes = _toy_nodes()
    with pytest.raises(ValueError):
        make_iid_clients(nodes, seed=0, names=["x", "y", "z"])  # four clients need four names


def test_fewer_engines_than_clients_raises():
    # only 3 test engines in total for 4 clients: some client would get none
    nodes = {
        "A": _toy_node("A", 10, 3, 1, 1),
        "B": _toy_node("B", 10, 3, 1, 2),
        "C": _toy_node("C", 10, 3, 1, 3),
        "D": _toy_node("D", 10, 3, 0, 4),
    }
    with pytest.raises(ValueError, match="test"):
        make_iid_clients(nodes, seed=0)


def test_pair_cosine_by_round_on_hand_built_diagnostics():
    def d(rnd, ab, ac, bc):
        return {"round": rnd, "clients": {
            "A": {"cos_to_others": {"B": ab, "C": ac}},
            "B": {"cos_to_others": {"A": ab, "C": bc}},
            "C": {"cos_to_others": {"A": ac, "B": bc}},
        }}

    runs = [
        {"participants": ["A", "B", "C"], "diagnostics": [d(1, 0.2, 0.4, 0.6), d(2, 0.0, 0.0, 0.0)]},
        {"participants": ["A", "B", "C"], "diagnostics": [d(1, 0.4, 0.4, 0.4)]},
    ]
    t = pair_cosine_by_round(runs)
    assert list(t.index) == [1, 2]
    # round 1: seed 1 mean 0.4 min 0.2 max 0.6; seed 2 mean 0.4 min 0.4 max 0.4 -> averages
    assert t.loc[1, "mean"] == pytest.approx(0.4)
    assert t.loc[1, "min"] == pytest.approx(0.3)
    assert t.loc[1, "max"] == pytest.approx(0.5)
    assert t.loc[2, "mean"] == pytest.approx(0.0)  # only one seed ran round 2


def test_settings_mismatches_catches_a_forgotten_flag():
    tcfg = T.TrainConfig(lr=3e-4, weight_decay=1e-4)
    stored = {
        "fed_config": dataclasses.asdict(fedavg.FedConfig()),
        "train_config": dataclasses.asdict(tcfg),
        "cnn_config": json.loads(json.dumps(dataclasses.asdict(CNNConfig(dropout=0.3)))),  # tuples become lists in JSON
    }
    same = settings_mismatches(stored, fedavg.FedConfig(), tcfg, CNNConfig(dropout=0.3))
    assert same == []
    forgot = settings_mismatches(stored, fedavg.FedConfig(), tcfg, CNNConfig(dropout=0.0))
    assert len(forgot) == 1 and "dropout" in forgot[0]
    other_seed = settings_mismatches(stored, fedavg.FedConfig(seed=5), dataclasses.replace(tcfg, seed=7), CNNConfig(dropout=0.3))
    assert other_seed == []  # the seed is not a setting of the comparison


def test_overall_rmse_weights_squared_errors_by_sample_count():
    # 3 samples with RMSE 1 and 1 sample with RMSE 5: sqrt((3*1 + 1*25) / 4) = sqrt(7)
    assert overall_rmse([1.0, 5.0], [3, 1]) == pytest.approx(np.sqrt(7.0))


def test_fedavg_runs_on_iid_clients_with_diagnostics():
    clients, _ = make_iid_clients(_toy_nodes(), seed=0)
    ccfg = CNNConfig(n_features=N_FEAT, window=WINDOW, channels=(4, 4), kernel=3, hidden=8, dropout=0.0)
    tcfg = T.TrainConfig(epochs=1, batch_size=16, patience=0)
    res, _ = fedavg.run_fedavg(
        clients, fedavg.FedConfig(rounds=2, local_epochs=1, seed=0), tcfg, ccfg, diagnostics=True
    )
    assert res["participants"] == list(clients)
    assert len(res["diagnostics"]) == 2
    assert set(res["on"]) == set(clients)
    assert len(pair_cosine_by_round([res])) == 2
