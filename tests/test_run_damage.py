"""Tests for the damage-gate runner, stage 1 (`federation.run_damage`) and for `evaluate_last` in FedAvg.

Hand-built numbers check the metrics and the decision rule; tiny made-up engines check the whole run. No NASA
data is needed, so these run in CI. They need torch.
"""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from federation import fedavg, run_damage
from loader import cmapss, prep
from models import train as T
from models.cnn1d import CNNConfig
from test_fedavg import CCFG as FED_CCFG, TCFG as FED_TCFG, fake_node
from test_prep import _cfg, _write_raw

TOY_CCFG = CNNConfig(n_features=2, window=3, channels=(4, 4), kernel=3, hidden=8)
TOY_TCFG = T.TrainConfig(epochs=2, batch_size=16, patience=0, seed=0)


# ------------------------------------------------------------------ pieces
def test_every_named_fault_has_an_injector_and_unknown_names_are_rejected():
    assert set(run_damage.STRONG) | set(run_damage.SUBTLE) == set(run_damage.SPECS)
    assert set(run_damage.STRONG).isdisjoint(run_damage.SUBTLE)
    for name in run_damage.SPECS:
        assert callable(run_damage.make_injector(name, ["sensor_2", "sensor_3"], 0.3))
    with pytest.raises(ValueError):
        run_damage.make_injector("nope", ["sensor_2"], 0.3)


def test_overall_rmse_combines_groups_by_their_squared_errors():
    assert run_damage.overall_rmse([3.0, 4.0], [1, 1]) == pytest.approx(math.sqrt(12.5))
    assert run_damage.overall_rmse([3.0, 4.0], [3, 1]) == pytest.approx(math.sqrt((3 * 9 + 16) / 4))
    assert run_damage.overall_rmse([5.0], [100]) == pytest.approx(5.0)


def _on(rmse, n):
    return {"test": {"rmse": rmse, "n": n}}


def test_summarize_run_on_hand_built_results():
    res = {
        "on": {"A": _on(10.0, 100), "B": _on(20.0, 100)},
        "on_last": {"A": _on(12.0, 100), "B": _on(24.0, 100)},
        "best_round": 7, "rounds_run": 30, "val_rmse": [18.0, 17.0, 16.0], "best_val_rmse": 15.5,
    }
    s = run_damage.summarize_run(res, "B")
    assert s["last"]["faulty_node"] == 24.0 and s["last"]["others"] == pytest.approx(12.0)
    assert s["last"]["all"] == pytest.approx(math.sqrt((100 * 144 + 100 * 576) / 200))
    assert s["best"]["all"] == pytest.approx(math.sqrt((100 * 100 + 100 * 400) / 200))
    assert (s["best_round"], s["rounds_run"], s["val_last"], s["val_best"]) == (7, 30, 16.0, 15.5)


def _summ(all_last, all_best=None, corrupted=0, touched=0.0):
    best = all_last if all_best is None else all_best
    return {
        "last": {"all": all_last, "faulty_node": all_last + 2.0, "others": all_last - 1.0},
        "best": {"all": best, "faulty_node": best + 2.0, "others": best - 1.0},
        "corrupted_engines": corrupted, "touched_windows": touched,
        "best_round": 10, "rounds_run": 30, "val_last": 1.0, "val_best": 1.0,
    }


def test_damage_table_and_the_every_seed_decision_rule_on_hand_built_numbers():
    clean = [10.0, 10.2, 9.8]
    results = {
        "clean": [_summ(v) for v in clean],
        "strong@0.4": [_summ(v + d, corrupted=30, touched=0.4) for v, d in zip(clean, (0.7, 0.7, 0.8))],
        "mixed@0.4": [_summ(v + d, corrupted=30, touched=0.4) for v, d in zip(clean, (0.6, 0.55, 0.4))],
        "weak@0.4": [_summ(v + d, corrupted=30, touched=0.4) for v, d in zip(clean, (0.1, 0.4, -0.1))],
    }
    t = run_damage.damage_table(results, material=0.5).set_index("run")
    assert t.loc["strong@0.4", "last_all"] == "+0.73 ± 0.05" and t.loc["strong@0.4", "material"] == "yes"
    assert t.loc["strong@0.4", "seeds_material"] == "3/3"
    assert t.loc["mixed@0.4", "seeds_material"] == "2/3" and t.loc["mixed@0.4", "material"] == "no"  # not in every seed
    assert t.loc["weak@0.4", "seeds_material"] == "0/3" and t.loc["weak@0.4", "material"] == "no"
    assert t.loc["strong@0.4", "corrupted_engines"] == 30.0 and t.loc["strong@0.4", "windows_touched"] == 0.4
    # the faulty node and the other nodes are shifted by the same amount in these made-up numbers
    assert t.loc["strong@0.4", "last_faulty_node"] == t.loc["strong@0.4", "last_all"]
    assert not run_damage.is_material(np.array([]), 0.5)
    c = run_damage.clean_table(results).set_index("model")
    assert c.loc["last round", "all"] == "10.00 ± 0.16"


# ------------------------------------------------------------------ FedAvg: last-round model
def test_evaluate_last_adds_the_last_round_model_next_to_the_best_round():
    nodes = {s: fake_node(s, i) for i, s in enumerate(cmapss.SUBSETS)}
    res, _ = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=3, local_epochs=0), FED_TCFG, FED_CCFG, evaluate_last=True)
    # without local training every round is the same model, so the last round equals the best round
    assert json.dumps(res["on_last"], sort_keys=True) == json.dumps(res["on"], sort_keys=True)
    plain, _ = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=3, local_epochs=0), FED_TCFG, FED_CCFG)
    assert "on_last" not in plain
    trained, _ = fedavg.run_fedavg(nodes, fedavg.FedConfig(rounds=3, local_epochs=1), FED_TCFG, FED_CCFG, evaluate_last=True)
    assert list(trained["on_last"]) == list(nodes) and trained["rounds_run"] == 3


# ------------------------------------------------------------------ whole run on tiny engines
def _toy_setup(tmp_path):
    raw, proc, cfg = tmp_path / "raw", tmp_path / "processed", _cfg()
    raw.mkdir()
    for s in cmapss.SUBSETS:
        _write_raw(raw, subset=s)
        prep.save_node(prep.build_node(s, cfg, raw), proc / f"{s}.npz")
    return raw, proc, cfg


def test_damage_run_end_to_end_on_tiny_engines(tmp_path, capsys):
    raw, proc, cfg = _toy_setup(tmp_path)
    path = run_damage.main(
        processed_dir=proc, raw_dir=raw, out_dir=tmp_path / "out", node="FD004", shares=(0.5,),
        faults=("offset4", "label10"), n_seeds=2, fcfg=fedavg.FedConfig(rounds=2), tcfg=TOY_TCFG, ccfg=TOY_CCFG,
        prep_cfg=cfg, material=0.5,
    )
    data = json.loads(path.read_text())
    assert path.name == "damage_FD004.json" and data["node"] == "FD004" and data["seeds"] == [0, 1]
    assert set(data["results"]) == {"clean", "offset4@0.5", "label10@0.5"}
    assert all(len(v) == 2 for v in data["results"].values())
    assert all(r["corrupted_engines"] == 0 for r in data["results"]["clean"])
    for r in data["results"]["offset4@0.5"]:
        assert r["corrupted_engines"] == 2 and 0.0 < r["touched_windows"] < 1.0  # 50 percent of 4 training engines
        assert r["rounds_run"] == 2  # fixed rounds, no early stopping
    out = capsys.readouterr().out
    assert "Damage gate, stage 1" in out and "Clean control" in out and "material" in out


def test_damage_run_refuses_processed_files_that_do_not_match_the_raw_files(tmp_path):
    raw, proc, cfg = _toy_setup(tmp_path)
    prep.save_node(prep.build_node("FD004", _cfg(window=2), raw), proc / "FD004.npz")  # built with another window
    with pytest.raises(ValueError, match="does not match"):
        run_damage.main(processed_dir=proc, raw_dir=raw, out_dir=tmp_path / "out", node="FD004", faults=("offset4",),
                        n_seeds=1, fcfg=fedavg.FedConfig(rounds=1), tcfg=TOY_TCFG, ccfg=TOY_CCFG, prep_cfg=cfg)


def test_damage_run_rejects_unknown_node_and_fault_names(tmp_path):
    with pytest.raises(ValueError):
        run_damage.main(node="FD009")
    with pytest.raises(ValueError):
        run_damage.main(node="FD004", faults=("nope",), prep_cfg=_cfg())
