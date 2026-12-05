"""Entrena la dinámica (etapa 2) con la cabeza B1 (determinista, MSE) sobre latentes
precomputados. Soporta la ablación de la sección 6: ruido de contexto sí/no."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from dynamics import Dynamics
from latent_data import (
    LatentWindowDataset, action_loss_weights, action_weights, collate_pad, list_latent_files,
    split_latents_by_level_seed,
)

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def masked_mse(z_hat, z, a, pad_mask, action_loss_w=None):
    """z_hat, z: (B, L, C, 16, 16). Compara z_hat[:, :-1] contra z[:, 1:], ignorando padding.

    action_loss_w (opcional): tensor (n_actions,) con 1/frecuencia_global por acción,
    usado para pesar más el error en frames cuya acción causante (a[:, :-1]) es rara --
    mitiga que el regresor ignore LEFT/UP por ser minoría en la pérdida agregada."""
    target_mask = (~pad_mask[:, 1:]).float().view(z.shape[0], -1, 1, 1, 1)
    if action_loss_w is not None:
        w = action_loss_w[a[:, :-1]].view(z.shape[0], -1, 1, 1, 1)
        target_mask = target_mask * w
    err = (z_hat[:, :-1] - z[:, 1:]) ** 2 * target_mask
    denom = target_mask.sum() * z.shape[2] * z.shape[3] * z.shape[4]
    return err.sum() / denom.clamp(min=1.0)


def run_epoch(model, loader, device, opt=None, context_noise=False, sigma_max=0.7, action_loss_w=None):
    training = opt is not None
    model.train(training)
    losses = []
    for batch in loader:
        z, a, pad_mask = (x.to(device) for x in batch[:3])
        anchor = batch[3].to(device) if len(batch) > 3 else None  # limpio: sin ruido de contexto

        if context_noise:
            sigma = torch.rand(z.shape[0], device=device) * sigma_max
            z_in = z + sigma.view(-1, 1, 1, 1, 1) * torch.randn_like(z)
        else:
            sigma = torch.zeros(z.shape[0], device=device)
            z_in = z

        z_hat = model(z_in, a, sigma=sigma, key_padding_mask=pad_mask, anchor=anchor)
        loss = masked_mse(z_hat, z, a, pad_mask, action_loss_w=action_loss_w)  # target siempre limpio

        if training:
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(loss.item())
    return sum(losses) / max(1, len(losses))


def main(exclude_data=None, epochs=40, batch_size=32, lr=3e-4, window=16, context_noise=False,
         balance_actions=True, weighted_loss=False, tag="b1", anchor=False, anchor_max_lag=48):
    device = get_device()
    print(f"device: {device}  tag: {tag}  context_noise: {context_noise}  "
          f"balance_actions: {balance_actions}  weighted_loss: {weighted_loss}")

    stats = np.load(LATENT_DIR / "norm_stats.npz")
    mean, std = stats["mean"], stats["std"]

    files = list_latent_files(LATENT_DIR)
    if exclude_data:  # p. ej. "colab_v2": reproduce un modelo entrenado antes de esos datos
        pref = tuple(exclude_data.split(","))
        files = [f for f in files if not f.parent.name.startswith(pref)]
    splits = split_latents_by_level_seed(files)
    lag = anchor_max_lag if anchor else None
    train_ds = LatentWindowDataset(splits["train"], mean, std, window=window, anchor_max_lag=lag)
    val_ds = LatentWindowDataset(splits["val"], mean, std, window=window, anchor_max_lag=lag)
    print(f"episodios train: {len(train_ds)}  val: {len(val_ds)}")

    if balance_actions:
        weights = action_weights(train_ds.episodes)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_pad)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_pad)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad)

    action_loss_w = action_loss_weights(train_ds.episodes).to(device) if weighted_loss else None

    model = Dynamics(window=window, n_anchor=int(anchor)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parámetros: {n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    best_val = float("inf")
    for epoch in range(epochs):
        train_loss = run_epoch(model, train_loader, device, opt=opt, context_noise=context_noise,
                                action_loss_w=action_loss_w)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, device, opt=None, context_noise=context_noise,
                                  action_loss_w=action_loss_w)
        dt = time.time() - t0
        print(f"epoch {epoch:3d}  train_loss {train_loss:.5f}  val_loss {val_loss:.5f}  ({dt:.0f}s)")

        ckpt = {
            "model": model.state_dict(), "mean": mean, "std": std, "window": window,
            "d_model": 512, "n_layers": 4, "n_heads": 8, "context_noise": context_noise,
            "n_anchor": int(anchor),
        }
        torch.save(ckpt, CKPT_DIR / f"dyn_{tag}_latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, CKPT_DIR / f"dyn_{tag}_best.pt")

    print(f"listo. checkpoint final en {CKPT_DIR / f'dyn_{tag}_latest.pt'}  (mejor val_loss={best_val:.5f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--context-noise", action="store_true")
    p.add_argument("--no-balance-actions", action="store_true")
    p.add_argument("--weighted-loss", action="store_true")
    p.add_argument("--tag", type=str, default="b1")
    p.add_argument("--anchor", action="store_true", help="frame ancla real (Dynamics n_anchor=1)")
    p.add_argument("--anchor-max-lag", type=int, default=48)
    p.add_argument("--exclude-data", default=None, help="prefijos de dirs a excluir, separados por coma")
    p.add_argument("--seed", type=int, default=None,
                   help="semilla de init/muestreo (no cambia el split de datos)")
    args = p.parse_args()
    if args.seed is not None:
        import random
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    main(exclude_data=args.exclude_data, epochs=args.epochs, context_noise=args.context_noise,
         balance_actions=not args.no_balance_actions, weighted_loss=args.weighted_loss, tag=args.tag,
         anchor=args.anchor, anchor_max_lag=args.anchor_max_lag)
