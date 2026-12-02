"""Fine-tuning con rollouts cortos (mitigación #2 de exposure bias, sección 2.03 de la
propuesta): desenrolla `rollout_steps` pasos usando las propias predicciones del modelo
como contexto, y propaga gradiente solo en el último paso. Esto es justo lo que falta
cuando el entrenamiento de un solo paso (train_dynamics.py) deja un modelo que no es
estable encadenando sus propias predicciones -- la causa real de que el rollout
autorregresivo "salte" en vez de evolucionar suavemente.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from dynamics import Dynamics
from latent_data import action_weights, list_latent_files, split_latents_by_level_seed, LatentWindowDataset

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def rollout_loss(model, z, a, rollout_steps, device):
    """z, a: (B, L, ...) con L == window + 1 (ventanas completas, sin padding).
    ctx_len frames reales de arranque, luego `rollout_steps` predicciones encadenadas;
    gradiente solo fluye en la última."""
    b, l = a.shape
    ctx_len = l - rollout_steps
    assert ctx_len >= 1

    z_ctx = z[:, :ctx_len]
    a_ctx = a[:, :ctx_len]
    sigma = torch.zeros(b, device=device)  # el contexto YA es "ruidoso": son predicciones propias

    for step in range(rollout_steps):
        t = ctx_len + step
        z_hat = model(z_ctx, a_ctx, sigma=sigma)[:, -1]
        if step < rollout_steps - 1:
            z_hat = z_hat.detach()
        z_ctx = torch.cat([z_ctx, z_hat.unsqueeze(1)], dim=1)
        a_ctx = torch.cat([a_ctx, a[:, t:t + 1]], dim=1)

    pred = z_ctx[:, -1]
    target = z[:, -1]
    return F.mse_loss(pred, target)


def main(epochs=60, batch_size=32, lr=1e-4, window=16, rollout_steps=4,
         init_tag="b1_noise", out_tag="b1_rollout_ft"):
    device = get_device()
    print(f"device: {device}  init: {init_tag}  rollout_steps: {rollout_steps}")

    stats = np.load(LATENT_DIR / "norm_stats.npz")
    mean, std = stats["mean"], stats["std"]

    files = list_latent_files(LATENT_DIR)
    splits = split_latents_by_level_seed(files)
    # solo episodios con largo >= window+1: así cada ventana tiene L == window+1 exacto,
    # sin padding, lo que simplifica el desenrollado.
    full_len = window + 1
    train_eps = [e for e in splits["train"] if len(e["actions"]) >= full_len]
    val_eps = [e for e in splits["val"] if len(e["actions"]) >= full_len]
    print(f"episodios (len>={full_len}) train: {len(train_eps)}  val: {len(val_eps)}")

    train_ds = LatentWindowDataset(train_eps, mean, std, window=window)
    val_ds = LatentWindowDataset(val_eps, mean, std, window=window)

    weights = action_weights(train_ds.episodes)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    ckpt = torch.load(CKPT_DIR / f"dyn_{init_tag}_latest.pt", map_location=device, weights_only=False)
    model = Dynamics(window=window, d_model=ckpt.get("d_model", 512),
                      n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8)).to(device)
    model.load_state_dict(ckpt["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    best_val = float("inf")
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for z, a in train_loader:
            z, a = z.to(device), a.to(device)
            loss = rollout_loss(model, z, a, rollout_steps, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_losses = [rollout_loss(model, z.to(device), a.to(device), rollout_steps, device).item()
                          for z, a in val_loader]
        val_loss = sum(val_losses) / max(1, len(val_losses))
        dt = time.time() - t0
        print(f"epoch {epoch:3d}  train_loss {sum(train_losses)/len(train_losses):.5f}  "
              f"val_loss {val_loss:.5f}  ({dt:.0f}s)")

        out_ckpt = {
            "model": model.state_dict(), "mean": mean, "std": std, "window": window,
            "d_model": 512, "n_layers": 4, "n_heads": 8, "context_noise": True,
        }
        torch.save(out_ckpt, CKPT_DIR / f"dyn_{out_tag}_latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(out_ckpt, CKPT_DIR / f"dyn_{out_tag}_best.pt")

    print(f"listo. checkpoint final en {CKPT_DIR / f'dyn_{out_tag}_latest.pt'}  (mejor val_loss={best_val:.5f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--rollout-steps", type=int, default=4)
    p.add_argument("--init-tag", type=str, default="b1_noise")
    p.add_argument("--out-tag", type=str, default="b1_rollout_ft")
    args = p.parse_args()
    main(epochs=args.epochs, rollout_steps=args.rollout_steps, init_tag=args.init_tag, out_tag=args.out_tag)
