"""Entrena la variante diffusion de la dinamica (dynamics_diffusion.py) desde cero sobre
latentes precomputados. Mismo dataset/esquema de balanceo de acciones que train_dynamics.py;
la diferencia es la perdida: eps-prediction (DDPM/DDIM, schedule coseno) en vez de MSE
directo sobre z_{t+1}.

Nota: no reusa action_loss_weights (ponderacion por-frame) -- en el modelo B1 determinista
esa intervencion desestabilizo el rollout (ver conversacion), asi que acá nos quedamos solo
con el oversampling de episodios por accion rara (action_weights), que si ayudo.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from dynamics_diffusion import DiffusionDynamics, alpha_bar
from latent_data import (
    LatentWindowDataset, action_weights, collate_pad, list_latent_files, split_latents_by_level_seed,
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


def diffusion_loss(model, z, a, pad_mask, device, context_noise=False, sigma_max=0.7, min_snr_gamma=None):
    """z, a: (B, L, ...). z[:, :-1] es el contexto (input al tronco, con el ruido de
    contexto que corresponda); z[:, 1:] es el target SIEMPRE limpio. Un t (nivel de ruido
    del target) por muestra del batch, compartido entre posiciones.

    min_snr_gamma (opcional): pondera la perdida por min(SNR(t), gamma)/SNR(t) (Hang et
    al. 2023, "Efficient Diffusion Training via Min-SNR Weighting"). La perdida uniforme
    sobre-pesa los pasos de ruido alto, donde eps_hat~=z_noisy casi sin importar la
    condicion -- eso diluye la señal de aprender a usar la accion. Esto reequilibra hacia
    los pasos de ruido medio/bajo, donde SI importa condicionar bien."""
    b, l = a.shape

    if context_noise:
        ctx_sigma = torch.rand(b, device=device) * sigma_max
        z_in = z + ctx_sigma.view(-1, 1, 1, 1, 1) * torch.randn_like(z)
    else:
        ctx_sigma = torch.zeros(b, device=device)
        z_in = z

    h = model.encode(z_in, a, sigma=ctx_sigma, key_padding_mask=pad_mask)
    h_ctx = h[:, :-1]
    z_t = z_in[:, :-1]
    z_target = z[:, 1:]  # limpio

    t = torch.rand(b, device=device)  # nivel de ruido del TARGET (denoising), no del contexto
    ab = alpha_bar(t).view(b, 1, 1, 1, 1)
    eps = torch.randn_like(z_target)
    z_noisy = torch.sqrt(ab) * z_target + torch.sqrt(1 - ab) * eps

    t_exp = t.view(b, 1).expand(b, l - 1)
    eps_hat = model.predict_eps(h_ctx, z_t, z_noisy, t_exp)

    target_mask = (~pad_mask[:, 1:]).float().view(b, -1, 1, 1, 1)
    err = (eps_hat - eps) ** 2 * target_mask

    if min_snr_gamma is not None:
        snr = (ab / (1 - ab)).clamp(min=1e-8)  # (B,1,1,1,1)
        w = (torch.clamp(snr, max=min_snr_gamma) / snr).view(b, 1, 1, 1, 1)
        err = err * w

    denom = target_mask.sum() * z.shape[2] * z.shape[3] * z.shape[4]
    return err.sum() / denom.clamp(min=1.0)


def run_epoch(model, loader, device, opt=None, context_noise=False, min_snr_gamma=None):
    training = opt is not None
    model.train(training)
    losses = []
    for z, a, pad_mask in loader:
        z, a, pad_mask = z.to(device), a.to(device), pad_mask.to(device)
        loss = diffusion_loss(model, z, a, pad_mask, device, context_noise=context_noise,
                               min_snr_gamma=min_snr_gamma)
        if training:
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(loss.item())
    return sum(losses) / max(1, len(losses))


def main(epochs=150, batch_size=32, lr=2e-4, window=16, context_noise=True,
         balance_actions=True, tag="b1_diffusion", head="concat", min_snr_gamma=None):
    device = get_device()
    print(f"device: {device}  tag: {tag}  context_noise: {context_noise}  balance_actions: {balance_actions}  "
          f"head: {head}  min_snr_gamma: {min_snr_gamma}")

    stats = np.load(LATENT_DIR / "norm_stats.npz")
    mean, std = stats["mean"], stats["std"]

    files = list_latent_files(LATENT_DIR)
    splits = split_latents_by_level_seed(files)
    train_ds = LatentWindowDataset(splits["train"], mean, std, window=window)
    val_ds = LatentWindowDataset(splits["val"], mean, std, window=window)
    print(f"episodios train: {len(train_ds)}  val: {len(val_ds)}")

    if balance_actions:
        weights = action_weights(train_ds.episodes)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_pad)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_pad)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad)

    model = DiffusionDynamics(window=window, head=head).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parametros: {n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    best_val = float("inf")
    for epoch in range(epochs):
        train_loss = run_epoch(model, train_loader, device, opt=opt, context_noise=context_noise,
                                min_snr_gamma=min_snr_gamma)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, device, opt=None, context_noise=context_noise,
                                  min_snr_gamma=min_snr_gamma)
        dt = time.time() - t0
        print(f"epoch {epoch:3d}  train_loss {train_loss:.5f}  val_loss {val_loss:.5f}  ({dt:.0f}s)")

        ckpt = {
            "model": model.state_dict(), "mean": mean, "std": std, "window": window,
            "d_model": 512, "n_layers": 4, "n_heads": 8, "context_noise": context_noise, "head": head,
        }
        torch.save(ckpt, CKPT_DIR / f"dyn_{tag}_latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, CKPT_DIR / f"dyn_{tag}_best.pt")

    print(f"listo. checkpoint final en {CKPT_DIR / f'dyn_{tag}_latest.pt'}  (mejor val_loss={best_val:.5f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--no-context-noise", action="store_true")
    p.add_argument("--no-balance-actions", action="store_true")
    p.add_argument("--tag", type=str, default="b1_diffusion")
    p.add_argument("--head", type=str, choices=["concat", "film"], default="concat")
    p.add_argument("--min-snr-gamma", type=float, default=None)
    args = p.parse_args()
    main(epochs=args.epochs, context_noise=not args.no_context_noise,
         balance_actions=not args.no_balance_actions, tag=args.tag, head=args.head,
         min_snr_gamma=args.min_snr_gamma)
