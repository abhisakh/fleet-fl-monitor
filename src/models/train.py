"""Training and evaluation helpers shared by the local-only, centralized and federated runs.

The same functions are used everywhere so that the three settings differ only in WHICH
data a model sees and how models are combined, not in how a model is trained:
  run_epoch  one pass over a data loader        (a Flower client will call this too)
  fit        epochs + early stopping on validation RMSE (local-only and centralized)
  predict / evaluate   RUL in cycles, RMSE and MAE
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .cnn1d import TARGET_SCALE


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 5  # stop when validation RMSE has not improved for this many epochs; 0 = never
    seed: int = 0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """y is in cycles; it is divided by TARGET_SCALE here."""
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32) / TARGET_SCALE)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


def run_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str = "cpu") -> float:
    """One training pass; returns the mean squared error on the scaled target."""
    model.train()
    loss_fn = nn.MSELoss()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / max(n, 1)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: str = "cpu", batch_size: int = 2048) -> np.ndarray:
    """Predicted RUL in cycles (the network output times TARGET_SCALE)."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i : i + batch_size], dtype=torch.float32, device=device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out) * TARGET_SCALE if out else np.zeros(0)


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(true, float)) ** 2)))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(true, float))))


def evaluate(model: nn.Module, X: np.ndarray, y_true: np.ndarray, device: str = "cpu") -> dict:
    pred = predict(model, X, device)
    return {"rmse": rmse(pred, y_true), "mae": mae(pred, y_true), "n": int(len(y_true))}


def fit(model: nn.Module, X_train, y_train, X_val, y_val, cfg: TrainConfig = TrainConfig(), device: str = "cpu") -> dict:
    """Train with Adam; keep the weights of the epoch with the lowest validation RMSE.

    Returns a history dict: per-epoch train loss and validation RMSE, the best epoch,
    and whether early stopping ended the run. Without validation data the model trains
    for all epochs and no early stopping is applied.
    """
    set_seed(cfg.seed)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = make_loader(X_train, y_train, cfg.batch_size, shuffle=True, seed=cfg.seed)
    hist = {"train_loss": [], "val_rmse": [], "best_epoch": 0, "stopped_early": False}
    best, best_state, since_best = float("inf"), copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, cfg.epochs + 1):
        hist["train_loss"].append(run_epoch(model, loader, opt, device))
        v = rmse(predict(model, X_val, device), y_val) if len(X_val) else float("nan")
        hist["val_rmse"].append(v)
        if not len(X_val):
            continue  # no validation data: train for all epochs, no early stopping
        if v < best:
            best, best_state, since_best = v, copy.deepcopy(model.state_dict()), 0
            hist["best_epoch"] = epoch
        else:
            since_best += 1
            if cfg.patience and since_best >= cfg.patience:
                hist["stopped_early"] = True
                break
    if len(X_val):
        model.load_state_dict(best_state)
    return hist
