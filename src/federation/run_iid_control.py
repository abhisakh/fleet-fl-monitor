"""IID control for the update analysis (design.md section 6, refinement a).

Question: are the near-zero cosines between clients' updates, seen when the four clients are the
four NASA subsets, caused by the DIFFERENCES between the subsets, or would any four clients show
them late in training (updates dominated by minibatch noise)?

Method: keep everything of the FedAvg run F (model, settings, validation selection, diagnostics)
and change only how the data is dealt to the four clients:
  * the pooled TRAINING ENGINES of all four subsets are dealt out whole, at random, to four IID
    clients; an engine is (source subset, unit) because unit numbers restart in every subset;
  * the client sizes keep the ORIGINAL UNEQUAL WEIGHTS (share of training windows of FD001 to
    FD004, about 0.126 / 0.330 / 0.157 / 0.387, computed from the data, not hard-coded): the
    shuffled engines are cut at the cumulative target shares, so the realised shares differ from
    the targets by less than one engine;
  * validation engines and test engines are dealt the same way, each split on its own, so no
    engine is split between clients and no engine is in both training and validation;
  * windows are never shuffled across clients (stride-1 windows of one engine are nearly identical).
The split seed is the training seed by default, so the three seeds also vary the split.

Limits to keep in mind: the windows stay normalised with the statistics of their SOURCE subset
(as in the processed files and in the pooled centralized model); the control uses four clients,
not eight; one local epoch per round, as in run F.

Reading guide (hypotheses to be decided by the numbers, not results): if the IID clients' mean
pairwise cosine also falls to about 0 in late rounds, the cosine of the real run says little about
fleet differences; if it stays clearly above 0, the fleet differences explain it. The IID FedAvg
model compared with the real FedAvg on the SAME validation windows and the SAME test engines
shows how much of FedAvg's gap to the pooled model is due to the differences between the subsets.

Run:
    PYTHONPATH=src python -m federation.run_iid_control --seeds 3 --dropout 0.3 --weight-decay 1e-4 --lr 3e-4 --tag _iid
    PYTHONPATH=src python -m federation.run_iid_control --quick     # 1 seed, 2 rounds: smoke test only
Use the same training settings as run F. Prints numbers only; writes results/runs/fedavg_iid_<n>seeds<tag>.json.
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

from baselines import run_cnn
from baselines.run_cnn import DEFAULT_OUT, _fmt, cnn_config_for, load_nodes
from federation import analysis, fedavg
from loader.prep import NodeData
from models import train as T
from models.cnn1d import CNNConfig

DEFAULT_NONIID = DEFAULT_OUT / "fedavg_3seeds_Fdiag.json"
DEFAULT_BASELINE = DEFAULT_OUT / "cnn_local_vs_pooled_3seeds_F.json"

_ARRAYS = {
    "train": ("X_train", "y_train", "y_train_raw", "units_train"),
    "val": ("X_val", "y_val", "y_val_raw", "units_val"),
    "test": ("X_test", "y_test", "y_test_raw", "units_test", "padded_test", "n_obs_test"),
}
_UNIT_STRIDE = 10_000  # engine id in a client = source index * stride + original unit number


# ------------------------------------------------------------------ the split
def _engines(node_list: list[NodeData], split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One entry per engine of a split: (source index, unit, number of windows)."""
    src, unit, count = [], [], []
    for s, node in enumerate(node_list):
        u, c = np.unique(getattr(node, f"units_{split}"), return_counts=True)
        src.append(np.full(len(u), s))
        unit.append(u)
        count.append(c)
    return np.concatenate(src), np.concatenate(unit), np.concatenate(count)


def _deal(counts: np.ndarray, shares: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Client index of every engine: shuffle the engines, then cut the shuffled order at the
    cumulative target shares of the windows (an engine goes to the client that holds its midpoint)."""
    order = rng.permutation(len(counts))
    c = counts[order].astype(float)
    mid = np.cumsum(c) - c / 2.0
    bounds = np.cumsum(shares)[:-1] * c.sum()
    assigned = np.searchsorted(bounds, mid, side="right")
    out = np.empty(len(counts), dtype=int)
    out[order] = assigned
    return out


def make_iid_clients(
    nodes: dict[str, NodeData], seed: int = 0, names: list[str] | None = None
) -> tuple[dict[str, NodeData], dict]:
    """Deal the engines of all nodes to len(nodes) IID clients that keep the nodes' unequal weights.

    Returns (clients, info). Client i gets the share of training windows that node i has.
    Raises ValueError if a client would get no engine in some split."""
    node_list = list(nodes.values())
    k = len(node_list)
    names = list(names) if names else [f"IID{i + 1}" for i in range(k)]
    if len(names) != k:
        raise ValueError(f"need {k} client names, got {len(names)}")
    n_train = np.array([len(n.X_train) for n in node_list], dtype=float)
    shares = n_train / n_train.sum()
    rng = np.random.default_rng(seed)

    owner: dict[str, list[np.ndarray]] = {}  # split -> per source node: client index of each window
    for split in ("train", "val", "test"):
        src, unit, count = _engines(node_list, split)
        per_node: list[np.ndarray] = []
        if len(count) == 0:
            owner[split] = [np.zeros(0, dtype=int) for _ in node_list]
            continue
        client = _deal(count, shares, rng)
        if len(np.unique(client)) < k:
            raise ValueError(f"too few {split} engines to give every one of the {k} clients at least one")
        lookup = {(int(s), int(u)): int(c) for s, u, c in zip(src, unit, client)}
        for s, node in enumerate(node_list):
            units = getattr(node, f"units_{split}")
            uniq, inv = np.unique(units, return_inverse=True)
            per_uniq = np.array([lookup[(s, int(u))] for u in uniq], dtype=int)
            per_node.append(per_uniq[inv] if len(units) else np.zeros(0, dtype=int))
        owner[split] = per_node

    n_feat = node_list[0].X_train.shape[2]
    clients: dict[str, NodeData] = {}
    rows = []
    for c, name in enumerate(names):
        fields: dict[str, np.ndarray] = {}
        for split, arrays in _ARRAYS.items():
            for a in arrays:
                parts = []
                for s, node in enumerate(node_list):
                    arr = getattr(node, a)[owner[split][s] == c]
                    if a.startswith("units_"):
                        arr = arr + s * _UNIT_STRIDE
                    parts.append(arr)
                fields[a] = np.concatenate(parts)
        clients[name] = NodeData(
            subset=name,
            config=node_list[0].config,
            cond_keys=[],
            cond_mean=np.zeros((0, n_feat)),
            cond_std=np.zeros((0, n_feat)),
            **fields,
        )
        row = {
            "client": name,
            "share_target": round(float(shares[c]), 3),
            "share_actual": round(float(len(fields["X_train"]) / n_train.sum()), 3),
            "train_engines": int(len(np.unique(fields["units_train"]))),
            "val_engines": int(len(np.unique(fields["units_val"]))),
            "test_engines": int(len(fields["units_test"])),
            "train_windows": int(len(fields["X_train"])),
        }
        for s, src_name in enumerate(nodes):
            row[f"train_from_{src_name}"] = round(
                float((owner["train"][s] == c).sum() / max(len(fields["X_train"]), 1)), 3
            )
        rows.append(row)
    return clients, {"seed": seed, "clients": rows}


# ------------------------------------------------------------------ tables
def pair_cosine_by_round(runs: list[dict]) -> pd.DataFrame:
    """Per round: mean, min and max over the client PAIRS of the cosine between the two updates,
    averaged over the seeds that ran that round. Needs runs made with diagnostics."""
    names = runs[0]["participants"]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    per_round: dict[int, list] = {}
    for run in runs:
        for d in run["diagnostics"]:
            vals = [d["clients"][a]["cos_to_others"][b] for a, b in pairs]
            per_round.setdefault(d["round"], []).append((np.mean(vals), np.min(vals), np.max(vals)))
    rows = {r: np.mean(v, axis=0) for r, v in sorted(per_round.items())}
    return pd.DataFrame(rows, index=["mean", "min", "max"]).T.rename_axis("round").round(3)


def overall_rmse(rmse_by_node: list[float], n_by_node: list[int]) -> float:
    """RMSE over all samples of several nodes together (squared errors weighted by sample count)."""
    n = np.asarray(n_by_node, dtype=float)
    r = np.asarray(rmse_by_node, dtype=float)
    return float(np.sqrt((n * r**2).sum() / n.sum()))


def overall_test_rmse(run: dict) -> float:
    """RMSE of a run's selected global model over all test engines of all clients (capped labels)."""
    return overall_rmse(
        [m["test"]["rmse"] for m in run["on"].values()], [m["test"]["n"] for m in run["on"].values()]
    )


def headline_table(
    iid_runs: list[dict], noniid_runs: list[dict] | None, base_runs: list[dict] | None, nodes
) -> pd.DataFrame:
    """Same validation windows and same test engines in every row (the engines are only dealt
    differently): best pooled validation RMSE and RMSE over all test engines, mean ± std over seeds."""
    rows = []
    if noniid_runs:
        rows.append({
            "setting": "FedAvg, four NASA subsets as clients",
            "best_pooled_val_rmse": _fmt(np.array([r["best_val_rmse"] for r in noniid_runs])),
            "all_test_engines_rmse": _fmt(np.array([overall_test_rmse(r) for r in noniid_runs])),
        })
    rows.append({
        "setting": "FedAvg, IID clients with the same weights",
        "best_pooled_val_rmse": _fmt(np.array([r["best_val_rmse"] for r in iid_runs])),
        "all_test_engines_rmse": _fmt(np.array([overall_test_rmse(r) for r in iid_runs])),
    })
    if base_runs:
        try:
            per_node = np.array(
                [np.asarray(run_cnn._collect(base_runs, "pooled", s, "test", "rmse"), dtype=float) for s in nodes]
            )
            n = np.array([len(nodes[s].X_test) for s in nodes], dtype=float)[:, None]
            pooled = np.sqrt((n * per_node**2).sum(axis=0) / n.sum())
            rows.append({
                "setting": "pooled centralized (Step 2)",
                "best_pooled_val_rmse": "n/a",
                "all_test_engines_rmse": _fmt(pooled),
            })
        except (KeyError, IndexError, TypeError, ValueError):
            pass
    return pd.DataFrame(rows)


def settings_mismatches(stored: dict, fcfg, tcfg, ccfg) -> list[str]:
    """Differences between the settings of this run and those stored in the real-subset run's JSON
    (fed_config, train_config, cnn_config; the seed is ignored because every seed is run).
    An empty list means the comparison with that run is valid."""
    now = {
        "fed_config": json.loads(json.dumps(dataclasses.asdict(fcfg))),
        "train_config": json.loads(json.dumps(dataclasses.asdict(tcfg))),
        "cnn_config": json.loads(json.dumps(dataclasses.asdict(ccfg))),
    }
    out = []
    for section, current in now.items():
        old = stored.get(section, {})
        for key, value in current.items():
            if key != "seed" and key in old and old[key] != value:
                out.append(f"{section}.{key}: stored {old[key]!r}, now {value!r}")
    return out


# ------------------------------------------------------------------ main
def main(
    processed_dir: Path | None = None,
    out_dir: Path | None = None,
    n_seeds: int = 3,
    fcfg: fedavg.FedConfig = fedavg.FedConfig(),
    tcfg: T.TrainConfig = T.TrainConfig(),
    ccfg: CNNConfig | None = None,
    dropout: float = 0.0,
    noniid: Path | None = None,
    baseline: Path | None = None,
    split_seed: int | None = None,
    tag: str = "",
) -> Path:
    nodes = load_nodes(processed_dir)
    ccfg = ccfg or cnn_config_for(nodes, CNNConfig(dropout=dropout))
    seeds = list(range(n_seeds))
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731
    # Read the real-subset run first and compare settings BEFORE the long run starts.
    noniid = Path(noniid or DEFAULT_NONIID)
    noniid_doc = json.loads(noniid.read_text()) if noniid.is_file() else None
    noniid_runs = noniid_doc["runs"] if noniid_doc else None
    if noniid_runs is not None and "diagnostics" not in noniid_runs[0]:
        noniid_runs = None
    differences = settings_mismatches(noniid_doc, fcfg, tcfg, ccfg) if noniid_runs else []
    if differences:
        log("WARNING: settings differ from the real-subset run; the comparison will NOT be valid (stop with Ctrl-C "
            "and fix the flags if unintended): " + "; ".join(differences))
    t0 = time.time()
    runs, infos = [], []
    for seed in seeds:
        clients, info = make_iid_clients(nodes, seed if split_seed is None else split_seed)
        res, _ = fedavg.run_fedavg(clients, dataclasses.replace(fcfg, seed=seed), tcfg, ccfg, diagnostics=True)
        res["split"] = info
        runs.append(res)
        infos.append(info)
        log(f"seed {seed}: best round {res['best_round']} of {res['rounds_run']} run")
    log(f"done in {time.time() - t0:.0f} s")

    baseline = Path(baseline or DEFAULT_BASELINE)
    base_runs = json.loads(baseline.read_text())["runs"] if baseline.is_file() else None

    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fedavg_iid_{n_seeds}seeds{tag}.json"
    path.write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fed_config": dataclasses.asdict(fcfg),
        "train_config": dataclasses.asdict(tcfg),
        "cnn_config": dataclasses.asdict(ccfg),
        "split_seed": split_seed,
        # the file NAME, not its absolute path: the run JSONs are tracked in git
        "noniid_file": noniid.name if noniid_runs else None,
        "settings_differ_from_noniid": differences,
        "seeds": seeds,
        "runs": runs,
    }, indent=1))

    print("# IID control: FedAvg with engines dealt at random to clients with the original weights (numbers only)\n")
    print(f"seeds: {seeds} (split seed = training seed unless given); up to {fcfg.rounds} rounds, {fcfg.local_epochs} "
          f"local epoch(s) per round, batch {tcfg.batch_size}, lr {tcfg.lr}, weight decay {tcfg.weight_decay}, "
          f"dropout {ccfg.dropout}, patience {tcfg.patience} rounds\n")
    if differences:
        print(f"WARNING: the settings differ from those stored in {noniid.name}, so the comparison with the "
              "real-subset run is NOT valid:\n  " + "\n  ".join(differences) + "\n")
    print("## Client sizes and mixture, split of seed 0 (train_from_* = share of the client's training windows "
          "that come from each NASA subset)\n")
    print(pd.DataFrame(infos[0]["clients"]).to_string(index=False))
    print("\n## Mean, min and max over the 6 client pairs of the cosine between the two updates, per round "
          "(mean over seeds)\n")
    iid_cos = pair_cosine_by_round(runs)
    if noniid_runs:
        print(pd.concat({"iid": iid_cos, "four_subsets": pair_cosine_by_round(noniid_runs)}, axis=1).to_string())
    else:
        print(f"NOTE: {noniid.name} not found or without diagnostics: only the IID rows are shown.\n")
        print(iid_cos.to_string())
    min_round = 3
    print(f"\n## IID clients: per-client update analysis (rounds {min_round} and later; mean ± std over seeds)\n")
    print(analysis.client_table(runs, min_round).to_string(index=False))
    print("\nCosine between clients' updates (mean over rounds and seeds):\n")
    print(analysis.cosine_matrix(runs, min_round).to_string())
    print("\nOne-round counterfactual (validation RMSE of the aggregate without the row's client minus the "
          "full aggregate):\n")
    print(analysis.influence_table(runs, min_round).to_string())
    print("\n## Same validation windows and same test engines, different client split\n")
    print(headline_table(runs, noniid_runs, base_runs, nodes).to_string(index=False))
    print(f"\nFull results: {path} (git-ignored)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--local-epochs", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 rounds: smoke test only")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="fixed seed of the engine split (default: the training seed)")
    ap.add_argument("--noniid", default=None, help="JSON of the real-subset run made with --diagnostics")
    ap.add_argument("--baseline", default=None, help="JSON of the Step 2 run")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tcfg = T.TrainConfig()
    for field, value in (("lr", a.lr), ("weight_decay", a.weight_decay), ("patience", a.patience)):
        if value is not None:
            tcfg = dataclasses.replace(tcfg, **{field: value})
    fcfg = fedavg.FedConfig()
    if a.rounds:
        fcfg = dataclasses.replace(fcfg, rounds=a.rounds)
    if a.local_epochs:
        fcfg = dataclasses.replace(fcfg, local_epochs=a.local_epochs)
    kw = dict(dropout=a.dropout, noniid=a.noniid, baseline=a.baseline, split_seed=a.split_seed)
    if a.quick:
        main(n_seeds=1, fcfg=dataclasses.replace(fcfg, rounds=2), tcfg=tcfg, tag=a.tag or "_quick", **kw)
    else:
        main(n_seeds=a.seeds, fcfg=fcfg, tcfg=tcfg, tag=a.tag, **kw)
