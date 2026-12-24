"""Modèles de classification de séquences de landmarks.

Toutes les architectures prennent un tenseur (B, T, D) et rendent des logits (B, C).

* ``mlp``         baseline sans modélisation temporelle : statistiques (moyenne,
                  écart-type, max) sur le temps puis perceptron multicouche ;
* ``lstm`` / ``gru``  réseaux récurrents bidirectionnels (2 couches) ;
* ``cnn1d``       convolutions temporelles dilatées (type TCN) ;
* ``transformer`` petit encodeur Transformer (2 couches, 4 têtes).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPPool(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * 3, hidden * 2), nn.BatchNorm1d(hidden * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        stats = torch.cat([x.mean(1), x.std(1), x.amax(1)], dim=-1)
        return self.net(stats)


class RNNClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3,
                 cell: str = "gru", **_):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden * 4, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))

    def forward(self, x):
        h, _ = self.rnn(self.proj(x))
        pooled = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return self.head(pooled)


class TemporalCNN(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3, **_):
        super().__init__()
        layers, ch = [], in_dim
        for dilation in (1, 2, 4):
            layers += [nn.Conv1d(ch, hidden, kernel_size=3, padding=dilation, dilation=dilation),
                       nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout)]
            ch = hidden
        self.conv = nn.Sequential(*layers)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))  # (B, H, T)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=-1))


class TransformerClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3,
                 max_len: int = 128, **_):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=hidden * 2, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        h = self.norm(self.encoder(h))
        return self.head(h.mean(1))


MODELS = {
    "mlp": MLPPool,
    "lstm": lambda **kw: RNNClassifier(cell="lstm", **kw),
    "gru": lambda **kw: RNNClassifier(cell="gru", **kw),
    "cnn1d": TemporalCNN,
    "transformer": TransformerClassifier,
}


def build_model(name: str, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Modèle inconnu '{name}'. Choix : {list(MODELS)}")
    return MODELS[name](in_dim=in_dim, n_classes=n_classes, hidden=hidden, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path, model: nn.Module, model_name: str, signs: list[str], in_dim: int,
                    standardizer_state: dict, cfg: dict, extra: dict | None = None) -> None:
    torch.save({
        "model_name": model_name,
        "state_dict": model.state_dict(),
        "signs": signs,
        "in_dim": in_dim,
        "hidden": cfg["training"]["hidden"],
        "dropout": cfg["training"]["dropout"],
        "standardizer": standardizer_state,
        "seq_len": cfg["data"]["seq_len"],
        "use_velocity": cfg["features"]["use_velocity"],
        "tracking": dict(cfg["tracking"]),
        "extra": extra or {},
    }, path)


def load_checkpoint(path, device: str = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], ckpt["in_dim"], len(ckpt["signs"]), ckpt["hidden"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt
