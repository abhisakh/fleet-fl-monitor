"""Step 5 (damage gate), stage 1: how much does corrupted training data of ONE node hurt the global model,
when nothing filters it (no gate)?

Setup (design.md section 6, Step 5; refinements h and l):
  * one node is the "faulty" node; a share (default 40 percent) of ITS TRAINING ENGINES is corrupted by an
    engine-level injector (faults/engine_faults.py) through the `build_node` hook; validation and test
    engines of every node stay clean, so the damage is measured on a clean fleet;
  * FedAvg (the plain-PyTorch reference) with all four nodes, FIXED rounds (default 30, no early stopping),
    the same settings as run F otherwise; the clean control uses the same fixed rounds;
  * paired by seed: the clean run and the faulty run of one seed have the same initial model and the same
    client seeds, so they differ only by the corrupted training data (and by the node's own normalisation
    statistics, `fit_stats_on`; default "modified": the node normalises the data it has, faults included);
  * the corrupted engines differ between seeds (`inject_seed` = seed), so the result does not depend on one
    lucky or unlucky choice of engines.

Reported (RMSE in cycles on the test engines, capped labels): all 707 test engines together (primary), the
faulty node's own test engines, the other three nodes' test engines; for the model of the LAST round (the
rule is decided on this one) and for the best round by pooled validation RMSE (the server's usual choice,
which can hide some damage because the validation windows are clean). Damage = faulty minus clean, paired.

Decision rule, to be fixed BEFORE the runs (`--material`, default 0.5 cycles; the seed-to-seed noise of a
clean run is about 0.2 to 0.3): the corruption is "material" if the paired RMSE increase of the last-round model on all test engines is
at least the threshold in EVERY seed. If no fault is material, a gate has little to protect (rethink before
building more). This script does NOT use any gate; Gate 1 comes in stage 2, only for faults that are material.

Limits to state in any write-up: synthetic faults of our own choice; one faulty node at a time; the faulty node's
clean validation windows still enter the pooled validation that picks the best round; three seeds give only a rough
spread; the NASA data are simulated engines.

Run (needs `python -m loader.prep`; about 5 minutes per seed and run, an estimate, not measured):
    PYTHONPATH=src python -m federation.run_damage --node FD004 --share 0.4 --faults oor12 stuck50 label10 offset4 gain16 \\
        --seeds 3 --dropout 0.3 --weight-decay 1e-4 --lr 3e-4 --tag _pilot
    PYTHONPATH=src python -m federation.run_damage --quick      # 1 seed, 2 rounds, 1 fault: smoke test only
Prints numbers only; writes results/runs/damage_<node><tag>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.run_cnn import DEFAULT_OUT, cnn_config_for, load_nodes
from faults import engine_faults as ef
from federation import fedavg
from loader import cmapss, prep
from loader.prep import PrepConfig
from models import train as T
from models.cnn1d import CNNConfig

# name -> (family, strength); strengths in standard deviations of the sensor per condition, cycles, or factors
SPECS = {
    "oor12": ("out_of_range", 12.0),  # 15 cycles shifted by 12 std (a gross fault)
    "stuck50": ("stuck", 0.5),  # one sensor frozen from 50 percent of the engine's life
    "label10": ("label_shift", 10.0),  # the whole engine's RUL label moved by +-10 cycles
    "offset4": ("offset_step", 4.0),  # one sensor shifted by 4 std from 30 percent of life (held-out family)
    "gain16": ("gain_error", 1.6),  # one sensor's deviation multiplied by 1.6 (held-out family)
    "gain11": ("gain_error", 1.1),  # subtle: Gate 1 mostly misses it
    "jump5": ("jump", 5.0),  # subtle: one-cycle spike of 5 std
    "offset1": ("offset_step", 1.0),  # subtle: shift of 1 std
}
STRONG = ("oor12", "stuck50", "label10", "offset4", "gain16")
SUBTLE = ("gain11", "jump5", "offset1")


def make_injector(name: str, sensors: list[str], share: float):
    if name not in SPECS:
        raise ValueError(f"unknown fault {name!r}; choose from {sorted(SPECS)}")
    family, s = SPECS[name]
    if family == "out_of_range":
        return ef.out_of_range(sensors, share=share, magnitude=s)
    if family == "stuck":
        return ef.stuck(sensors, share=share, start_frac=s)
    if family == "label_shift":
        return ef.label_noise(share=share, magnitude=s, mode="shift")
    if family == "offset_step":
        return ef.offset_step(sensors, share=share, size=s)
    if family == "gain_error":
        return ef.gain_error(sensors, share=share, gain=s)
    return ef.jump(sensors, share=share, magnitude=s)


# ------------------------------------------------------------------ metrics
def overall_rmse(rmses, counts) -> float:
    """RMSE over several groups of engines together: sqrt of the count-weighted mean of the squared RMSEs."""
    r, n = np.asarray(rmses, dtype=float), np.asarray(counts, dtype=float)
    return float(np.sqrt((n * r**2).sum() / n.sum()))


def summarize_run(res: dict, faulty: str) -> dict:
    """Test RMSE of one run (needs `evaluate_last=True`): all engines, the faulty node's, the other nodes'."""
    out = {}
    for key, on in (("last", res["on_last"]), ("best", res["on"])):
        names = list(on)
        others = [t for t in names if t != faulty]
        out[key] = {
            "all": overall_rmse([on[t]["test"]["rmse"] for t in names], [on[t]["test"]["n"] for t in names]),
            "faulty_node": float(on[faulty]["test"]["rmse"]),
            "others": overall_rmse([on[t]["test"]["rmse"] for t in others], [on[t]["test"]["n"] for t in others]),
        }
    out.update(best_round=int(res["best_round"]), rounds_run=int(res["rounds_run"]),
               val_last=float(res["val_rmse"][-1]), val_best=float(res["best_val_rmse"]))
    return out


def paired(clean: list[dict], faulty: list[dict], key: str, metric: str) -> np.ndarray:
    """Per seed: metric of the faulty run minus metric of the clean run (positive = the corruption hurt)."""
    return np.array([f[key][metric] - c[key][metric] for c, f in zip(clean, faulty)], dtype=float)


def is_material(diffs: np.ndarray, threshold: float) -> bool:
    return bool(len(diffs) and (np.asarray(diffs) >= threshold).all())


def _signed(v: np.ndarray, digits: int = 2) -> str:
    return f"{v.mean():+.{digits}f} ± {v.std(ddof=0):.{digits}f}"


def damage_table(results: dict, material: float) -> pd.DataFrame:
    """One row per corrupted run: paired RMSE increase (mean ± std over seeds) for the last-round and the
    best-round model, on all test engines, on the faulty node and on the other nodes, and the decision."""
    clean = results["clean"]
    rows = []
    for label, runs in results.items():
        if label == "clean":
            continue
        d_last = paired(clean, runs, "last", "all")
        rows.append(
            {
                "run": label,
                "corrupted_engines": round(float(np.mean([r["corrupted_engines"] for r in runs])), 1),
                "windows_touched": round(float(np.mean([r["touched_windows"] for r in runs])), 3),
                "last_all": _signed(d_last),
                "last_faulty_node": _signed(paired(clean, runs, "last", "faulty_node")),
                "last_others": _signed(paired(clean, runs, "last", "others")),
                "best_all": _signed(paired(clean, runs, "best", "all")),
                "seeds_material": f"{int((d_last >= material).sum())}/{len(d_last)}",
                "material": "yes" if is_material(d_last, material) else "no",
            }
        )
    return pd.DataFrame(rows)


def clean_table(results: dict) -> pd.DataFrame:
    """Absolute test RMSE of the clean control (mean ± std over seeds)."""
    rows = []
    for key in ("last", "best"):
        row = {"model": f"{key} round"}
        for metric in ("all", "faulty_node", "others"):
            v = np.array([r[key][metric] for r in results["clean"]])
            row[metric] = f"{v.mean():.2f} ± {v.std(ddof=0):.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ running
def main(
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    node: str = "FD004",
    shares: tuple = (0.4,),
    faults: tuple = STRONG,
    n_seeds: int = 3,
    fcfg: fedavg.FedConfig = fedavg.FedConfig(rounds=30),
    tcfg: T.TrainConfig = T.TrainConfig(),
    ccfg: CNNConfig | None = None,
    dropout: float = 0.0,
    prep_cfg: PrepConfig = PrepConfig(),
    fit_stats_on: str = "modified",
    material: float = 0.5,
    tag: str = "",
) -> Path:
    if node not in cmapss.SUBSETS:
        raise ValueError(f"unknown node {node!r}")
    for f in faults:
        make_injector(f, list(prep_cfg.features), 0.5)  # validates the names early
    tcfg = dataclasses.replace(tcfg, patience=0)  # fixed rounds, no early stopping
    clean_nodes = load_nodes(processed_dir)
    raw = Path(raw_dir or cmapss.DEFAULT_RAW_DIR)
    if prep.fingerprint(prep.build_node(node, prep_cfg, raw)) != prep.fingerprint(clean_nodes[node]):
        raise ValueError(f"data/processed/{node}.npz does not match the raw files and PrepConfig; run loader.prep again")
    ccfg = ccfg or cnn_config_for(clean_nodes, CNNConfig(dropout=dropout))
    seeds = list(range(n_seeds))
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731

    plan = [("clean", None)] + [(f"{f}@{sh:g}", (f, sh)) for f in faults for sh in shares]
    results: dict[str, list] = {}
    for label, spec in plan:
        results[label] = []
        for seed in seeds:
            t0 = time.time()
            nodes = dict(clean_nodes)
            meta = {"corrupted_engines": 0, "touched_windows": 0.0}
            if spec is not None:
                f, sh = spec
                bad = prep.build_node(node, prep_cfg, raw, injector=make_injector(f, list(prep_cfg.features), sh),
                                      inject_seed=seed, fit_stats_on=fit_stats_on)
                nodes[node] = bad
                bad_units = set(int(u) for u in bad.faults["unit"])
                meta = {"corrupted_engines": len(bad_units),
                        "touched_windows": float(np.isin(bad.units_train, list(bad_units)).mean())}
            res, _ = fedavg.run_fedavg(nodes, dataclasses.replace(fcfg, seed=seed), tcfg, ccfg, evaluate_last=True)
            summary = summarize_run(res, node)
            summary.update(meta)
            results[label].append(summary)
            log(f"{label}, seed {seed}: all-engine RMSE last round {summary['last']['all']:.2f}, "
                f"best round {summary['best']['all']:.2f} ({time.time() - t0:.0f} s)")

    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"damage_{node}{tag}.json"
    path.write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "node": node, "shares": list(shares), "faults": list(faults),
        "specs": {f: SPECS[f] for f in faults}, "fit_stats_on": fit_stats_on, "material_threshold": material,
        "fed_config": dataclasses.asdict(fcfg), "train_config": dataclasses.asdict(tcfg),
        "cnn_config": dataclasses.asdict(ccfg), "seeds": seeds, "results": results,
    }, indent=1))

    print("# Damage gate, stage 1: corrupted training engines of one node, no gate (numbers only)\n")
    print(f"faulty node {node}; shares {list(shares)} of its training engines; faults {list(faults)}; "
          f"FedAvg {fcfg.rounds} fixed rounds, {fcfg.local_epochs} local epoch(s); lr {tcfg.lr}, weight decay "
          f"{tcfg.weight_decay}, dropout {ccfg.dropout}; node statistics fitted on the {fit_stats_on} data; "
          f"seeds {seeds}; test RMSE in cycles, capped labels\n")
    print("## Clean control (absolute RMSE, mean ± std over seeds)\n")
    print(clean_table(results).to_string(index=False))
    print(f"\n## Damage = faulty minus clean, paired by seed (positive = worse); material = increase of at least "
          f"{material:g} cycles in every seed for the last-round model on all test engines\n")
    print(damage_table(results, material).to_string(index=False))
    print(f"\nFull results: {path} (git-ignored)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--node", default="FD004", choices=list(cmapss.SUBSETS))
    ap.add_argument("--share", type=float, nargs="+", default=[0.4], help="share(s) of the node's training engines to corrupt")
    ap.add_argument("--faults", nargs="+", default=list(STRONG), choices=sorted(SPECS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--fit-stats-on", choices=["modified", "clean"], default="modified")
    ap.add_argument("--material", type=float, default=0.5, help="decision threshold in cycles, fix it before the runs")
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 rounds, 1 fault: smoke test only")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tcfg = T.TrainConfig()
    for field, value in (("lr", a.lr), ("weight_decay", a.weight_decay)):
        if value is not None:
            tcfg = dataclasses.replace(tcfg, **{field: value})
    fcfg = fedavg.FedConfig(rounds=30)
    if a.rounds:
        fcfg = dataclasses.replace(fcfg, rounds=a.rounds)
    if a.local_epochs:
        fcfg = dataclasses.replace(fcfg, local_epochs=a.local_epochs)
    n_seeds, faults, tag = a.seeds, tuple(a.faults), a.tag
    if a.quick:
        n_seeds, faults, tag = 1, faults[:1], a.tag or "_quick"
        fcfg = dataclasses.replace(fcfg, rounds=2)
    main(node=a.node, shares=tuple(a.share), faults=faults, n_seeds=n_seeds, fcfg=fcfg, tcfg=tcfg,
         dropout=a.dropout, fit_stats_on=a.fit_stats_on, material=a.material, tag=tag)
