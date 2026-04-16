"""Training utilities: Adam + cosine LR, early stopping, per-run seeding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class FitResult:
    best_val: float
    epochs: int


def fit_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int,
    lr: float,
    patience: int,
    horizon: int,
) -> FitResult:
    """MSE loss; cosine annealing per epoch; early stopping on val MSE."""
    model = model.to(device)
    opt = Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    sched = CosineAnnealingLR(opt, T_max=max_epochs)
    best_val = float("inf")
    best_state = None
    bad = 0

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            if yb.dim() == 1:
                yb = yb.unsqueeze(-1)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                if yb.dim() == 1:
                    yb = yb.unsqueeze(-1)
                pred = model(xb)
                val_losses.append(torch.mean((pred - yb) ** 2).item())
        val_mse = float(np.mean(val_losses))
        if val_mse < best_val - 1e-9:
            best_val = val_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(best_val=best_val, epochs=epoch + 1)


def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    concat_fn: Callable[[list[torch.Tensor]], np.ndarray] | None = None,
) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            pred = model(xb)
            outs.append(pred.cpu())
    if concat_fn is not None:
        return concat_fn(outs)
    return torch.cat(outs, dim=0).numpy()


def fit_submodels_vmd(
    build_model: Callable[[], nn.Module],
    train_loaders: list[DataLoader],
    val_loaders: list[DataLoader],
    device: torch.device,
    max_epochs: int,
    lr: float,
    patience: int,
    horizon: int,
    desc: str = "submodels",
) -> list[nn.Module]:
    models = []
    for k, (tl, vl) in enumerate(zip(train_loaders, val_loaders)):
        m = build_model()
        fit_torch_model(m, tl, vl, device, max_epochs, lr, patience, horizon)
        models.append(m)
        print(f"[{desc}] IMF {k + 1}/{len(train_loaders)} done.")
    return models


def predict_vmd_sum(
    models: list[nn.Module],
    test_loaders: list[DataLoader],
    device: torch.device,
    horizon: int,
) -> np.ndarray:
    preds = []
    for m, tl in zip(models, test_loaders):
        p = predict_loader(m, tl, device)
        preds.append(p)
    stacked = np.stack(preds, axis=0)
    return np.sum(stacked, axis=0)
