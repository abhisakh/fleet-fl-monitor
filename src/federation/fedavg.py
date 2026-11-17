"""Sub-step 3a: FedAvg in plain PyTorch. A small reference implementation that serves as the
oracle for the Flower run (3b): same model, same training code, same data, so a Flower
run can be checked against it.

One round: every participating node starts from the global weights, trains `local_epochs`
epochs on its own training windows (fresh Adam each round), and the server averages the
returned weights with weights proportional to the number of training windows of each node
(McMahan et al., FedAvg). All participating nodes take part in every round; there is no
sampling and no dropout of nodes.

Selection of the final model uses VALIDATION data only: after every round the global model is
scored on the pooled validation windows of the PARTICIPATING nodes (the same criterion that
early stopping uses for the pooled centralized model), the weights of the best round are kept,
and training stops after `patience` rounds without improvement (patience comes from
TrainConfig, so the rule is the same as for the other settings). Test engines are touched only
at the end.

`participants` lets a run train on a subset of the nodes (leave-one-node-out experiments); the
other nodes are then completely unseen during training and round selection, and are only
evaluated at the end. The seed of a client depends on the node's position in the FULL node
list, so a node's local training is identical whether or not other nodes take part.

`diagnostics=True` records, for every round and participating client, the size of its update,
its cosine similarity with the average update and with the other clients' updates, and the
validation RMSE of the global model that would result if that client were left out of the
round's average (a one-round counterfactual, no extra training). Diagnostics only read; the
training result is identical with and without them.

In a real deployment the server would not hold the nodes' validation windows; here it does,
to select a round in the simulation. Raw data never moves between nodes in the training
step itself, only weights do. This is NOT a privacy guarantee.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch

from baselines.run_cnn import evaluate_on_node
from loader.prep import NodeData
from models import train as T
from models.cnn1d import CNNConfig, build_model
from models.metrics import rmse

Weights = list[np.ndarray]


@dataclass(frozen=True)
class FedConfig:
    rounds: int = 30
    local_epochs: int = 1
    seed: int = 0


# ------------------------------------------------------------------ weights
def get_weights(model: torch.nn.Module) -> Weights:
    """Copy of every tensor of the model's state, in state_dict order."""
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_weights(model: torch.nn.Module, weights: Weights) -> None:
    keys = list(model.state_dict().keys())
    if len(keys) != len(weights):
        raise ValueError(f"model has {len(keys)} tensors, got {len(weights)}")
    model.load_state_dict({k: torch.as_tensor(w) for k, w in zip(keys, weights)}, strict=True)


def weighted_average(updates: list[tuple[Weights, int]]) -> Weights:
    """FedAvg aggregation: the average of the clients' weights, each client weighted by its
    number of training examples. Accumulated in float64, returned as float32."""
    total = sum(n for _, n in updates)
    if not updates or total <= 0:
        raise ValueError("need at least one update with a positive number of examples")
    out = []
    for i in range(len(updates[0][0])):
        acc = sum(w[i].astype(np.float64) * (n / total) for w, n in updates)
        out.append(acc.astype(np.float32))
    return out


def weighted_average_excluding(updates: list[tuple[Weights, int]], exclude: int) -> Weights:
    """The aggregate of all updates except the one at index `exclude` (weights renormalised)."""
    return weighted_average([u for i, u in enumerate(updates) if i != exclude])


def flatten(weights: Weights) -> np.ndarray:
    """All tensors of a model as one float64 vector."""
    return np.concatenate([w.astype(np.float64).ravel() for w in weights])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors; 0.0 if either has zero length."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


# ------------------------------------------------------------------ one client, one run
def client_seed(seed: int, round_: int, client: int) -> int:
    """Deterministic seed of one client in one round."""
    return seed * 100_003 + round_ * 1_009 + client


def local_update(
    model: torch.nn.Module,
    global_weights: Weights,
    node: NodeData,
    tcfg: T.TrainConfig,
    local_epochs: int,
    seed: int,
) -> tuple[Weights, int, float]:
    """Start from the global weights, train on the node's own training windows.
    Returns (new weights, number of training windows, last epoch's training loss)."""
    set_weights(model, global_weights)
    T.set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    loader = T.make_loader(node.X_train, node.y_train, tcfg.batch_size, shuffle=True, seed=seed)
    loss = float("nan")
    for _ in range(local_epochs):
        loss = T.run_epoch(model, loader, opt)
    return get_weights(model), len(node.X_train), float(loss)


def pooled_val_rmse(model: torch.nn.Module, nodes: dict[str, NodeData]) -> float:
    """RMSE over the validation windows of the given nodes together (windows, not nodes, are averaged)."""
    pred = np.concatenate([T.predict(model, n.X_val) for n in nodes.values()])
    true = np.concatenate([n.y_val for n in nodes.values()])
    return rmse(pred, true)


def _node_val_rmse(model: torch.nn.Module, nodes: dict[str, NodeData]) -> dict[str, float]:
    return {t: float(rmse(T.predict(model, n.X_val), n.y_val)) for t, n in nodes.items()}


def round_diagnostics(
    model: torch.nn.Module,
    global_before: Weights,
    global_after: Weights,
    updates: list[tuple[Weights, int]],
    names: list[str],
    eval_nodes: dict[str, NodeData],
) -> dict:
    """Read-only analysis of one round (validation windows only).

    full_val_rmse: validation RMSE per node of the global model after this round.
    clients[name]: weight (share of training windows), update_norm (L2 norm of the client's
    weight change), cos_to_mean (cosine with the weighted average update), cos_to_others,
    loo_val_rmse (validation RMSE per node of the aggregate WITHOUT this client; empty when
    only one client takes part).
    The model's weights are set back to `global_after` before returning.
    """
    base = flatten(global_before)
    deltas = [flatten(w) - base for w, _ in updates]
    n = np.array([n for _, n in updates], dtype=float)
    share = n / n.sum()
    mean_delta = sum(s * d for s, d in zip(share, deltas))
    set_weights(model, global_after)
    out = {"full_val_rmse": _node_val_rmse(model, eval_nodes), "clients": {}}
    for j, name in enumerate(names):
        loo = {}
        if len(updates) > 1:
            set_weights(model, weighted_average_excluding(updates, j))
            loo = _node_val_rmse(model, eval_nodes)
        out["clients"][name] = {
            "weight": float(share[j]),
            "update_norm": float(np.linalg.norm(deltas[j])),
            "cos_to_mean": cosine(deltas[j], mean_delta),
            "cos_to_others": {names[k]: cosine(deltas[j], deltas[k]) for k in range(len(names)) if k != j},
            "loo_val_rmse": loo,
        }
    set_weights(model, global_after)
    return out


def run_fedavg(
    nodes: dict[str, NodeData],
    fcfg: FedConfig,
    tcfg: T.TrainConfig,
    ccfg: CNNConfig,
    log=None,
    participants: list[str] | None = None,
    diagnostics: bool = False,
    evaluate_last: bool = False,
) -> tuple[dict, Weights]:
    """Run FedAvg on the participating nodes and evaluate the best round's global model on EVERY node.

    Returns (result dict that can be stored as JSON, weights of the selected global model).
    """
    all_names = list(nodes)
    part = list(all_names if participants is None else participants)
    if not part or any(s not in nodes for s in part) or len(set(part)) != len(part):
        raise ValueError(f"participants must be distinct node names from {all_names}, got {part}")
    train_nodes = {s: nodes[s] for s in part}
    model = build_model(ccfg, fcfg.seed)  # the global model
    scratch = build_model(ccfg, fcfg.seed)  # the clients train in this one
    global_w = get_weights(model)
    best_w, best, best_round, since = [w.copy() for w in global_w], float("inf"), 0, 0
    hist = {"train_loss": [], "val_rmse": []}
    diag = []
    stopped_early = False
    for r in range(1, fcfg.rounds + 1):
        prev_w = global_w
        updates, losses = [], []
        for s in part:
            w, n, loss = local_update(
                scratch, global_w, nodes[s], tcfg, fcfg.local_epochs, client_seed(fcfg.seed, r, all_names.index(s))
            )
            updates.append((w, n))
            losses.append((loss, n))
        global_w = weighted_average(updates)
        set_weights(model, global_w)
        hist["train_loss"].append(float(sum(l * n for l, n in losses) / sum(n for _, n in losses)))
        v = pooled_val_rmse(model, train_nodes)
        hist["val_rmse"].append(v)
        if diagnostics:
            diag.append({"round": r, **round_diagnostics(model, prev_w, global_w, updates, part, train_nodes)})
        if log:
            log(f"round {r}: pooled validation RMSE {v:.2f}")
        if v < best:
            best, best_w, best_round, since = v, [w.copy() for w in global_w], r, 0
        else:
            since += 1
            if tcfg.patience and since >= tcfg.patience:
                stopped_early = True
                break
    last_eval = {t: evaluate_on_node(model, nodes[t]) for t in all_names} if evaluate_last else None
    set_weights(model, best_w)
    result = {
        "seed": fcfg.seed,
        "config": {"rounds": fcfg.rounds, "local_epochs": fcfg.local_epochs},
        "participants": part,
        "held_out": [s for s in all_names if s not in part],
        "rounds_run": len(hist["val_rmse"]),
        "best_round": best_round,
        "stopped_early": stopped_early,
        "best_val_rmse": float(best),
        "train_loss": hist["train_loss"],
        "val_rmse": hist["val_rmse"],
        "on": {t: evaluate_on_node(model, nodes[t]) for t in all_names},
    }
    if diagnostics:
        result["diagnostics"] = diag
    if evaluate_last:  # the global model of the LAST round run (for fixed-round experiments), next to the best round in "on"
        result["on_last"] = last_eval
    return result, best_w


def run_experiment(
    nodes, seeds, fcfg: FedConfig, tcfg: T.TrainConfig, ccfg: CNNConfig, log=None,
    participants: list[str] | None = None, diagnostics: bool = False, evaluate_last: bool = False,
) -> list[dict]:
    runs = []
    for seed in seeds:
        res, _ = run_fedavg(
            nodes, dataclasses.replace(fcfg, seed=seed), tcfg, ccfg, log=None,
            participants=participants, diagnostics=diagnostics, evaluate_last=evaluate_last,
        )
        runs.append(res)
        if log:
            log(f"seed {seed}: best round {res['best_round']} of {res['rounds_run']} run")
    return runs
