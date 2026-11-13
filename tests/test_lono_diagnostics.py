"""Tests for leave-one-node-out runs, per-round diagnostics and their tables (tiny made-up nodes).

No NASA data is needed, so these run in CI. They need torch.
"""

import dataclasses
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baselines import run_cnn
from federation import analysis, fedavg, run_fedavg, run_lono
from loader import cmapss
from loader.prep import NodeData, PrepConfig, save_node
from models import train as T
from models.cnn1d import CNNConfig, build_model
from models.metrics import rmse

WINDOW, FEATURES = 6, 3
CCFG = CNNConfig(n_features=FEATURES, window=WINDOW, channels=(4, 4), kernel=3, hidden=8)
TCFG = T.TrainConfig(epochs=2, batch_size=16, patience=0, seed=0)
FCFG2 = fedavg.FedConfig(rounds=2, local_epochs=1, seed=0)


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


# ------------------------------------------------------------------ participants
def test_participants_train_only_those_nodes_and_everything_is_evaluated(nodes):
    res, _ = fedavg.run_fedavg(nodes, FCFG2, TCFG, CCFG, participants=["FD001", "FD003"])
    assert res["participants"] == ["FD001", "FD003"] and res["held_out"] == ["FD002", "FD004"]
    assert list(res["on"]) == list(nodes)


def test_held_out_node_data_has_no_influence_on_training_or_round_selection(nodes, one_thread):
    other = dict(nodes)
    other["FD002"] = fake_node("FD002", 99, n_train=33)
    other["FD004"] = fake_node("FD004", 98, n_train=44)
    a, wa = fedavg.run_fedavg(nodes, FCFG2, TCFG, CCFG, participants=["FD001", "FD003"])
    b, wb = fedavg.run_fedavg(other, FCFG2, TCFG, CCFG, participants=["FD001", "FD003"])
    assert_same_weights(wa, wb)
    assert a["val_rmse"] == b["val_rmse"] and a["best_round"] == b["best_round"]


def test_a_nodes_local_training_is_the_same_whoever_else_takes_part(nodes, one_thread):
    # FD001 has position 0 and FD003 position 2 in the full node list, so their seeds are fixed
    pair = {s: nodes[s] for s in ("FD001", "FD003")}
    w0 = fedavg.get_weights(build_model(CCFG, 4))
    scratch = build_model(CCFG, 4)
    updates = [
        fedavg.local_update(scratch, w0, nodes["FD001"], TCFG, 1, fedavg.client_seed(4, 1, 0))[:2],
        fedavg.local_update(scratch, w0, nodes["FD003"], TCFG, 1, fedavg.client_seed(4, 1, 2))[:2],
    ]
    expect = fedavg.weighted_average(updates)
    _, w = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=1, seed=4), TCFG, CCFG, participants=list(pair))
    assert_same_weights(w, expect)


def test_bad_participant_lists_are_rejected(nodes):
    for bad in ([], ["FD001", "FD001"], ["FD001", "FD009"]):
        with pytest.raises(ValueError):
            fedavg.run_fedavg(nodes, FCFG2, TCFG, CCFG, participants=bad)


# ------------------------------------------------------------------ diagnostics
def test_diagnostics_do_not_change_the_training_result(nodes, one_thread):
    a, wa = fedavg.run_fedavg(nodes, FCFG2, TCFG, CCFG)
    b, wb = fedavg.run_fedavg(nodes, FCFG2, TCFG, CCFG, diagnostics=True)
    assert_same_weights(wa, wb)
    assert a["val_rmse"] == b["val_rmse"]
    assert "diagnostics" not in a and len(b["diagnostics"]) == b["rounds_run"] == 2
    assert set(b["diagnostics"][0]["clients"]) == set(nodes)
    json.dumps(b)


def test_cosine_and_flatten_on_hand_calculated_vectors():
    assert fedavg.cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert fedavg.cosine(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(1.0)
    assert fedavg.cosine(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)
    assert fedavg.cosine(np.zeros(2), np.array([1.0, 0.0])) == 0.0
    flat = fedavg.flatten([np.array([[1, 2], [3, 4]], np.float32), np.array([5], np.float32)])
    np.testing.assert_allclose(flat, [1, 2, 3, 4, 5])


def test_weighted_average_excluding_on_hand_calculated_numbers():
    ups = [([np.array([1.0], np.float32)], 1), ([np.array([3.0], np.float32)], 1), ([np.array([5.0], np.float32)], 2)]
    np.testing.assert_allclose(fedavg.weighted_average_excluding(ups, 2)[0], [2.0])  # (1 + 3) / 2
    np.testing.assert_allclose(fedavg.weighted_average_excluding(ups, 0)[0], [13 / 3], rtol=1e-6)  # (3 + 10) / 3


def test_round_diagnostics_on_two_opposite_updates(nodes):
    names = ["FD001", "FD002"]
    ev = {s: nodes[s] for s in names}
    model = build_model(CCFG, 0)
    w0 = fedavg.get_weights(model)
    d = np.ones_like(w0[0])
    up1 = [w0[0] + d] + [w.copy() for w in w0[1:]]
    up2 = [w0[0] - d] + [w.copy() for w in w0[1:]]
    updates = [(up1, 1), (up2, 3)]
    after = fedavg.weighted_average(updates)
    diag = fedavg.round_diagnostics(model, w0, after, updates, names, ev)
    c1, c2 = diag["clients"]["FD001"], diag["clients"]["FD002"]
    assert (c1["weight"], c2["weight"]) == (pytest.approx(0.25), pytest.approx(0.75))
    assert c1["update_norm"] == pytest.approx(np.sqrt(w0[0].size), rel=1e-4)
    assert c2["update_norm"] == pytest.approx(np.sqrt(w0[0].size), rel=1e-4)
    assert c1["cos_to_others"]["FD002"] == pytest.approx(-1.0, abs=1e-4)
    # mean update = 0.25 d - 0.75 d = -0.5 d, so client 1 points against it and client 2 with it
    assert c1["cos_to_mean"] == pytest.approx(-1.0, abs=1e-4) and c2["cos_to_mean"] == pytest.approx(1.0, abs=1e-4)
    # leaving client 1 out leaves only update 2
    only2 = build_model(CCFG, 0)
    fedavg.set_weights(only2, up2)
    expect = rmse(T.predict(only2, nodes["FD002"].X_val), nodes["FD002"].y_val)
    assert c1["loo_val_rmse"]["FD002"] == pytest.approx(expect, rel=1e-5)
    assert set(c1["loo_val_rmse"]) == set(names) == set(diag["full_val_rmse"])
    assert_same_weights(fedavg.get_weights(model), after)  # the model is left at the new global weights


def test_without_local_training_every_counterfactual_equals_the_full_aggregate(nodes):
    res, _ = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=2, local_epochs=0), TCFG, CCFG, diagnostics=True)
    for rd in res["diagnostics"]:
        for c in rd["clients"].values():
            assert c["update_norm"] == 0.0 and c["cos_to_mean"] == 0.0
            for k, v in c["loo_val_rmse"].items():
                assert v == pytest.approx(rd["full_val_rmse"][k], rel=1e-9)


def test_influence_table_on_hand_built_diagnostics():
    run = {
        "participants": ["A", "B"],
        "diagnostics": [
            {
                "round": 3,
                "full_val_rmse": {"A": 10.0, "B": 20.0},
                "clients": {
                    "A": {"loo_val_rmse": {"A": 12.0, "B": 19.0}},
                    "B": {"loo_val_rmse": {"A": 10.5, "B": 25.0}},
                },
            }
        ],
    }
    t = analysis.influence_table([run], min_round=3)
    assert list(t.index) == ["without A", "without B"] and list(t.columns) == ["A", "B"]
    assert t.loc["without A", "A"] == "+2.00 ± 0.00"   # leaving A out hurts A
    assert t.loc["without A", "B"] == "-1.00 ± 0.00"   # and helps B: A was hurting B
    assert t.loc["without B", "B"] == "+5.00 ± 0.00"
    assert t.loc["without B", "A"] == "+0.50 ± 0.00"


def test_analysis_tables_on_a_real_small_run(nodes):
    runs = fedavg.run_experiment(nodes, [0, 1], fedavg.FedConfig(rounds=4), TCFG, CCFG, diagnostics=True)
    names = list(nodes)
    ct = analysis.client_table(runs, min_round=3)
    assert ct["node"].tolist() == names and {"weight", "update_norm", "cos_to_mean_update"} <= set(ct.columns)
    cm = analysis.cosine_matrix(runs, min_round=3)
    assert list(cm.index) == names and list(cm.columns) == names and np.isnan(cm.loc["FD001", "FD001"])
    it = analysis.influence_table(runs, min_round=3)
    assert it.shape == (4, 4) and list(it.index) == [f"without {s}" for s in names]
    single = fedavg.run_experiment(nodes, [0], FCFG2, TCFG, CCFG, participants=["FD001"], diagnostics=True)
    assert analysis.client_table(single).shape[0] == 1
    with pytest.raises(ValueError):
        analysis.influence_table(single)
    with pytest.raises(ValueError):
        analysis.client_table([{"participants": ["FD001"]}])


# ------------------------------------------------------------------ leave-one-node-out
def test_run_lono_covers_the_held_out_nodes(nodes):
    runs = run_lono.run_lono(nodes, [0], FCFG2, TCFG, CCFG, held_out=["FD003"])
    r = runs[0]
    assert list(r["fedavg"]) == ["FD003"] and list(r["pooled"]) == ["FD003"]
    assert r["fedavg"]["FD003"]["participants"] == ["FD001", "FD002", "FD004"]
    assert list(r["fedavg"]["FD003"]["on"]) == list(nodes) and list(r["pooled"]["FD003"]["on"]) == list(nodes)
    json.dumps(runs)
    with pytest.raises(ValueError):
        run_lono.run_lono(nodes, [0], FCFG2, TCFG, CCFG, held_out=["FD009"])


def test_unseen_and_influence_tables_against_all_node_references(nodes):
    base_runs = run_cnn.run_experiment(nodes, [0], TCFG, CCFG)
    fed_all = fedavg.run_experiment(nodes, [0], FCFG2, TCFG, CCFG)
    ref = run_lono.reference_rmse(fed_all, base_runs, list(nodes))
    runs = run_lono.run_lono(nodes, [0], FCFG2, TCFG, CCFG, held_out=["FD001", "FD002"])

    ut = run_lono.unseen_table(runs, nodes, ref)
    assert ut["held_out"].tolist() == ["FD001", "FD002"]
    assert {"trivial", "local_only", "fedavg_all", "fedavg_without", "pooled_all", "pooled_without"} <= set(ut.columns)

    it = run_lono.influence_table(runs, ref, list(nodes), "fedavg")
    assert list(it.index) == ["without FD001", "without FD002"] and list(it.columns) == list(nodes)
    delta = runs[0]["fedavg"]["FD001"]["on"]["FD002"]["test"]["rmse"] - ref["fedavg"][0]["FD002"]
    assert it.loc["without FD001", "FD002"] == f"{delta:+.2f} ± 0.00"
    delta_p = runs[0]["pooled"]["FD002"]["on"]["FD001"]["test"]["rmse"] - ref["pooled"][0]["FD001"]
    assert run_lono.influence_table(runs, ref, list(nodes), "pooled").loc["without FD002", "FD001"] == f"{delta_p:+.2f} ± 0.00"
    with pytest.raises(ValueError):
        run_lono.influence_table(runs, {}, list(nodes), "fedavg")


def _write_processed(nodes, tmp_path):
    proc = tmp_path / "processed"
    for s, node in nodes.items():
        save_node(node, proc / f"{s}.npz")
    return proc


def test_lono_main_with_and_without_reference_files(nodes, tmp_path, capsys):
    proc = _write_processed(nodes, tmp_path)
    base = run_cnn.main(processed_dir=proc, out_dir=tmp_path / "base", n_seeds=1, tcfg=TCFG, ccfg=CCFG)
    fed = run_fedavg.main(processed_dir=proc, out_dir=tmp_path / "fed", n_seeds=1, fcfg=FCFG2, tcfg=TCFG,
                          ccfg=CCFG, baseline=base)
    capsys.readouterr()

    path = run_lono.main(processed_dir=proc, out_dir=tmp_path / "lono", n_seeds=1, fcfg=FCFG2, tcfg=TCFG,
                         ccfg=CCFG, only=["FD003"], baseline=base, fedavg_all=fed)
    out = capsys.readouterr().out
    assert json.loads(path.read_text())["held_out"] == ["FD003"]
    assert "Held-out node" in out and "Influence on FedAvg" in out and "Influence on pooled training" in out

    run_lono.main(processed_dir=proc, out_dir=tmp_path / "lono2", n_seeds=1, fcfg=FCFG2, tcfg=TCFG, ccfg=CCFG,
                  only=["FD003"], baseline=tmp_path / "none.json", fedavg_all=tmp_path / "none2.json")
    out2 = capsys.readouterr().out
    assert "no all-node reference files found" in out2 and "Influence on" not in out2


def test_fedavg_runner_prints_the_update_analysis_when_asked(nodes, tmp_path, capsys):
    proc = _write_processed(nodes, tmp_path)
    run_fedavg.main(processed_dir=proc, out_dir=tmp_path / "fed", n_seeds=1, fcfg=FCFG2, tcfg=TCFG, ccfg=CCFG,
                    baseline=tmp_path / "none.json", diagnostics=True)
    out = capsys.readouterr().out
    assert "Per-client update analysis" in out and "One-round counterfactual" in out
    run_fedavg.main(processed_dir=proc, out_dir=tmp_path / "fed2", n_seeds=1, fcfg=FCFG2, tcfg=TCFG, ccfg=CCFG,
                    baseline=tmp_path / "none.json")
    assert "Per-client update analysis" not in capsys.readouterr().out
