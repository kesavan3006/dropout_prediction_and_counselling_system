"""PyTorch Multi-Layer Perceptron for dropout-probability prediction."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from backend import config as C


class DropoutMLP(nn.Module):
    """Linear -> BatchNorm -> ReLU -> Dropout blocks, sigmoid output in [0, 1]."""

    def __init__(self, input_dim: int, hidden: tuple[int, ...] = C.MLP_HIDDEN,
                 dropout: float = C.MLP_DROPOUT):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            prev = width
        layers += [nn.Linear(prev, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)
        self.input_dim, self.hidden, self.dropout = input_dim, tuple(hidden), dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def save_mlp(model: DropoutMLP, path: str | Path) -> None:
    torch.save({"state_dict": model.state_dict(), "input_dim": model.input_dim,
                "hidden": list(model.hidden), "dropout": model.dropout}, path)


def load_mlp(path: str | Path) -> DropoutMLP:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = DropoutMLP(ckpt["input_dim"], tuple(ckpt["hidden"]), ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def predict_proba(model: DropoutMLP, X) -> "np.ndarray":
    import numpy as np
    model.eval()
    return model(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy()
