"""PyTorch bottleneck autoencoder for learning compact audio latent embeddings.

Trains strictly on locally extracted waveform features from
``music_features_v2.csv`` (never Spotify API audio features — AGENTS.md §6).
Auto-selects CUDA, then MPS (``torch >= 2.6``), then CPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def select_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        ver = tuple(
            int(p) for p in torch.__version__.split("+", 1)[0].split(".")[:2] if p.isdigit()
        )
        if ver >= (2, 6):
            return torch.device("mps")
    return torch.device("cpu")


class TrackAutoencoder(nn.Module):
    """Symmetric MLP autoencoder producing L2-normalized latent track vectors."""

    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return nn.functional.normalize(z, p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


@dataclass
class TrainResult:
    model: TrackAutoencoder
    embeddings: np.ndarray
    losses: list[float]
    device: str


def train_autoencoder(
    vectors: np.ndarray,
    latent_dim: int = 16,
    hidden_dim: int = 64,
    epochs: int = 150,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    device: str | None = None,
    seed: int = 42,
) -> TrainResult:
    """Fit ``TrackAutoencoder`` on tier-weighted feature vectors."""
    n_tracks, input_dim = vectors.shape
    if n_tracks < 100:
        logger.warning(
            "Training autoencoder on only %d tracks — treat embeddings as a prototype "
            "until more tracks are extracted.",
            n_tracks,
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = select_device(device)

    model = TrackAutoencoder(
        input_dim=input_dim,
        latent_dim=min(latent_dim, input_dim),
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    x_tensor = torch.from_numpy(vectors.astype(np.float32))
    loader = DataLoader(
        TensorDataset(x_tensor),
        batch_size=min(batch_size, max(1, n_tracks)),
        shuffle=True,
    )

    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        seen = 0
        for (batch,) in loader:
            batch = batch.to(dev)
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch)
            seen += len(batch)
        losses.append(epoch_loss / max(1, seen))

    model.eval()
    with torch.no_grad():
        emb = model.encode(x_tensor.to(dev)).cpu().numpy().astype(np.float32)

    return TrainResult(model=model, embeddings=emb, losses=losses, device=str(dev))


def save_artifacts(
    result: TrainResult,
    spotify_uris: list[str],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Save model checkpoint (``.pt``) and latent embeddings (``.npz``)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "autoencoder.pt"
    emb_path = out / "latent_embeddings.npz"
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "input_dim": result.model.input_dim,
            "latent_dim": result.model.latent_dim,
            "hidden_dim": result.model.hidden_dim,
            "losses": result.losses,
            "device": result.device,
        },
        ckpt_path,
    )
    np.savez_compressed(
        emb_path,
        spotify_uris=np.array(spotify_uris, dtype=object),
        embeddings=result.embeddings,
    )
    return ckpt_path, emb_path


def load_checkpoint(ckpt_path: str | Path, device: str | None = None) -> TrackAutoencoder:
    dev = select_device(device)
    payload = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model = TrackAutoencoder(
        input_dim=payload["input_dim"],
        latent_dim=payload["latent_dim"],
        hidden_dim=payload["hidden_dim"],
    ).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
