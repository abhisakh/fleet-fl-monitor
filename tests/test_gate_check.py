"""Tests for federation/gate_check.py (false-block rate of a naive trial-aggregation gate). Hand-built runs."""

import numpy as np
import pytest

from federation.gate_check import (
    all_cells,
    blocks,
    cell_effects,
    false_block_table,
    mean_effect_table,
    per_round_table,
    pooled_rmse,
    val_counts,
)


def _diag(rnd, full, loo_a, loo_b):
    return {
        "round": rnd,
        "full_val_rmse": full,
        "clients": {"A": {"loo_val_rmse": loo_a}, "B": {"loo_val_rmse": loo_b}},
    }


def _run(diagnostics):
    return {
        "participants": ["A", "B"],
        "on": {"A": {"val": {"n": 100}}, "B": {"val": {"n": 300}}},
        "diagnostics": diagnostics,
    }


# Round 3: leaving A out makes A worse (10 -> 14) and B better (20 -> 19);
#          leaving B out makes B much worse (20 -> 30) and A slightly worse (10 -> 11).
ROUND3 = _diag(3, {"A": 10.0, "B": 20.0}, {"A": 14.0, "B": 19.0}, {"A": 11.0, "B": 30.0})


def test_pooled_rmse_weights_squared_errors_by_window_count():
    assert pooled_rmse({"A": 10.0, "B": 20.0}, {"A": 100, "B": 300}, ["A", "B"]) == pytest.approx(
        np.sqrt((100 * 100 + 300 * 400) / 400)
    )
    assert pooled_rmse({"A": 10.0, "B": 20.0}, {"A": 100, "B": 300}, ["B"]) == pytest.approx(20.0)


def test_val_counts_reads_the_validation_window_count():
    assert val_counts(_run([ROUND3])) == {"A": 100, "B": 300}


def test_effects_of_leaving_a_node_out_by_hand():
    cells = {c["node"]: c for c in cell_effects(_run([ROUND3]), min_round=3)}
    full = np.sqrt((100 * 100 + 300 * 400) / 400)
    without_a = np.sqrt((100 * 14.0**2 + 300 * 19.0**2) / 400)
    without_b = np.sqrt((100 * 11.0**2 + 300 * 30.0**2) / 400)
    assert cells["A"]["overall"] == pytest.approx(without_a - full)  # negative: better without A overall
    assert cells["B"]["overall"] == pytest.approx(without_b - full)  # positive: B helps overall
    assert cells["A"]["others"] == pytest.approx(19.0 - 20.0)  # effect on B alone
    assert cells["B"]["others"] == pytest.approx(11.0 - 10.0)  # effect on A alone
    assert cells["A"]["worst_other"] == pytest.approx(-1.0)


def test_rules_block_a_node_that_hurts_the_others_and_keep_one_that_helps():
    cells = {c["node"]: c for c in cell_effects(_run([ROUND3]), min_round=3)}
    for rule in ("overall", "others", "all_others"):
        assert blocks(cells["A"], rule, 0.0)  # leaving A out is better overall and for the only other node
        assert not blocks(cells["B"], rule, 0.0)
    assert not blocks(cells["A"], "others", 1.5)  # a margin larger than the 1.0 gain stops the block
    assert blocks(cells["A"], "others", 0.5)


def test_min_round_leaves_out_early_rounds_but_a_very_short_run_falls_back():
    early = _diag(1, {"A": 10.0, "B": 20.0}, {"A": 11.0, "B": 21.0}, {"A": 12.0, "B": 22.0})
    run = _run([early, ROUND3])
    assert {c["round"] for c in cell_effects(run, min_round=3)} == {3}
    assert {c["round"] for c in cell_effects(_run([early]), min_round=3)} == {1}


def test_false_block_table_counts_cells_per_node_and_any_node():
    quiet = _diag(4, {"A": 10.0, "B": 20.0}, {"A": 12.0, "B": 21.0}, {"A": 11.0, "B": 25.0})  # nobody blocked
    runs = [_run([ROUND3, quiet]), _run([ROUND3, quiet])]  # 2 seeds x 2 rounds
    t = false_block_table(runs, min_round=3, margins=(0.0,)).set_index("rule")
    assert t.loc["overall", "A"] == pytest.approx(0.5)  # blocked in round 3 of both seeds
    assert t.loc["overall", "B"] == pytest.approx(0.0)
    assert t.loc["overall", "any_node"] == pytest.approx(0.5)


def test_mean_effect_table_and_per_round_table_have_the_expected_shape():
    runs = [_run([ROUND3]), _run([ROUND3])]
    t = mean_effect_table(runs, min_round=3)
    assert list(t["node"]) == ["A", "B"] and set(t.columns) == {"node", "overall", "others"}
    pr = per_round_table(runs, "overall", 0.0)
    assert pr.loc[3, "A"] == "2/2" and pr.loc[3, "B"] == "0/2"
    assert len(all_cells(runs, 3)) == 4  # 2 seeds x 1 round x 2 nodes
