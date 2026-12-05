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
from data import BASE_DIRS
from latent_data import (
    action_loss_weights, action_weights, list_latent_files, split_latents_by_level_seed, LatentWindowDataset,
)

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def rollout_loss(model, z, a, rollout_steps, device, action_loss_w=None, noise_sigma=0.0,
                 loss_all_steps=False, bptt=False, anchor=None):
    """z, a: (B, L, ...) con L == window + 1 (ventanas completas, sin padding).
    ctx_len frames reales de arranque, luego `rollout_steps` predicciones encadenadas;
    gradiente solo fluye en la última.

    noise_sigma (opcional): ruido real inyectado en el INPUT del modelo en cada paso del
    rollout (no se guarda en z_ctx, que sigue limpio) -- debe coincidir con el ruido que
    se inyecta en inferencia (ver INFER_SIGMA en demo_pygame.py). Sin esto hay un
    desajuste train/inferencia: entrenamos asumiendo contexto limpio (sigma=0) pero en
    inferencia inyectamos ruido real para evitar que el rollout converja a un punto fijo
    -- el modelo nunca vio ese regimen en el fine-tuning de rollout (ver arquitectura_actual.html, seccion 06).

    action_loss_w (opcional): tensor (n_actions,) con 1/frecuencia_global por acción --
    pesa el error del frame final por la acción que lo causó (a[:, -2]), para que una
    acción rara (p. ej. salto) dentro de la ventana no se diluya en la pérdida agregada.

    loss_all_steps: promedia la perdida sobre TODAS las predicciones encadenadas, no solo
    la ultima. Motivo: medido que el modelo erosiona una escena inmovil paso a paso (la deriva
    crece desde el paso 1); con perdida solo en el ultimo paso, los primeros pasos encadenados
    nunca se corrigen directamente.
    bptt: el gradiente atraviesa toda la cadena (sin .detach() entre pasos), asi el modelo
    aprende tambien a no dejar errores que perjudiquen las predicciones siguientes."""
    b, l = a.shape
    ctx_len = l - rollout_steps
    assert ctx_len >= 1

    z_ctx = z[:, :ctx_len]
    a_ctx = a[:, :ctx_len]
    sigma = torch.full((b,), noise_sigma, device=device)

    step_losses = []
    for step in range(rollout_steps):
        t = ctx_len + step
        z_in = z_ctx + noise_sigma * torch.randn_like(z_ctx) if noise_sigma > 0 else z_ctx
        z_hat = model(z_in, a_ctx, sigma=sigma, anchor=anchor)[:, -1]
        if loss_all_steps and step < rollout_steps - 1:
            step_losses.append(F.mse_loss(z_hat, z[:, t]))  # z[:, t] = frame que predice este paso
        if step < rollout_steps - 1 and not bptt:
            z_hat = z_hat.detach()
        z_ctx = torch.cat([z_ctx, z_hat.unsqueeze(1)], dim=1)
        a_ctx = torch.cat([a_ctx, a[:, t:t + 1]], dim=1)

    pred = z_ctx[:, -1]
    target = z[:, -1]
    if action_loss_w is not None:
        w = action_loss_w[a[:, -2]]  # accion real que causo el frame final
        per_sample = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))
        last = (per_sample * w).mean()
    else:
        last = F.mse_loss(pred, target)
    if loss_all_steps:
        return (sum(step_losses) + last) / rollout_steps
    return last


def main(exclude_data=None, epochs=60, batch_size=32, lr=1e-4, window=16, rollout_steps=4,
         init_tag="b1_noise", out_tag="b1_rollout_ft", weighted_loss=False,
         loss_weight_power=0.5, loss_weight_clip_max=10.0, noise_sigma=0.0, no_extra_data=False,
         loss_all_steps=False, bptt=False):
    device = get_device()
    print(f"device: {device}  init: {init_tag}  rollout_steps: {rollout_steps}  weighted_loss: {weighted_loss}  "
          f"loss_all_steps: {loss_all_steps}  bptt: {bptt}")

    stats = np.load(LATENT_DIR / "norm_stats.npz")
    mean, std = stats["mean"], stats["std"]

    files = list_latent_files(LATENT_DIR)
    if exclude_data:  # p. ej. "colab_v2": reproduce un modelo entrenado antes de esos datos
        pref = tuple(exclude_data.split(","))
        files = [f for f in files if not f.parent.name.startswith(pref)]
    if no_extra_data:  # solo dirs humanos (+ espejo), sin colab_*
        files = [f for f in files if f.parent.name in BASE_DIRS]
    splits = split_latents_by_level_seed(files)
    # solo episodios con largo >= window+1: así cada ventana tiene L == window+1 exacto,
    # sin padding, lo que simplifica el desenrollado.
    full_len = window + 1
    train_eps = [e for e in splits["train"] if len(e["actions"]) >= full_len]
    val_eps = [e for e in splits["val"] if len(e["actions"]) >= full_len]
    print(f"episodios (len>={full_len}) train: {len(train_eps)}  val: {len(val_eps)}")

    ckpt = torch.load(CKPT_DIR / f"dyn_{init_tag}_latest.pt", map_location=device, weights_only=False)
    n_anchor = ckpt.get("n_anchor", 0)
    lag = ckpt.get("anchor_max_lag", 48) if n_anchor else None
    train_ds = LatentWindowDataset(train_eps, mean, std, window=window, anchor_max_lag=lag)
    val_ds = LatentWindowDataset(val_eps, mean, std, window=window, anchor_max_lag=lag)

    weights = action_weights(train_ds.episodes)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    action_loss_w = (action_loss_weights(train_ds.episodes, power=loss_weight_power,
                                          clip_max=loss_weight_clip_max).to(device)
                      if weighted_loss else None)

    model = Dynamics(window=window, d_model=ckpt.get("d_model", 512),
                      n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8),
                      n_anchor=n_anchor).to(device)
    model.load_state_dict(ckpt["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    best_val = float("inf")
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            z, a = batch[0].to(device), batch[1].to(device)
            anc = batch[2].to(device) if len(batch) > 2 else None
            loss = rollout_loss(model, z, a, rollout_steps, device, action_loss_w=action_loss_w,
                                 noise_sigma=noise_sigma, loss_all_steps=loss_all_steps, bptt=bptt,
                                 anchor=anc)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_losses = [rollout_loss(model, b[0].to(device), b[1].to(device), rollout_steps, device,
                                        action_loss_w=action_loss_w, noise_sigma=noise_sigma,
                                        loss_all_steps=loss_all_steps, bptt=bptt,
                                        anchor=b[2].to(device) if len(b) > 2 else None).item()
                          for b in val_loader]
        val_loss = sum(val_losses) / max(1, len(val_losses))
        dt = time.time() - t0
        print(f"epoch {epoch:3d}  train_loss {sum(train_losses)/len(train_losses):.5f}  "
              f"val_loss {val_loss:.5f}  ({dt:.0f}s)")

        out_ckpt = {
            "model": model.state_dict(), "mean": mean, "std": std, "window": window,
            "d_model": 512, "n_layers": 4, "n_heads": 8, "context_noise": True,
            "n_anchor": n_anchor,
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
    p.add_argument("--weighted-loss", action="store_true")
    p.add_argument("--loss-weight-power", type=float, default=0.5)
    p.add_argument("--loss-weight-clip-max", type=float, default=10.0)
    p.add_argument("--noise-sigma", type=float, default=0.0)
    p.add_argument("--no-extra-data", action="store_true")
    p.add_argument("--loss-all-steps", action="store_true", help="perdida en cada paso encadenado")
    p.add_argument("--bptt", action="store_true", help="gradiente a traves de toda la cadena")
    p.add_argument("--exclude-data", default=None, help="prefijos de dirs a excluir, separados por coma")
    p.add_argument("--seed", type=int, default=None,
                   help="semilla de init/muestreo (no cambia el split de datos)")
    args = p.parse_args()
    if args.seed is not None:
        import random
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    main(exclude_data=args.exclude_data, epochs=args.epochs, rollout_steps=args.rollout_steps, init_tag=args.init_tag, out_tag=args.out_tag,
         weighted_loss=args.weighted_loss, loss_weight_power=args.loss_weight_power,
         loss_weight_clip_max=args.loss_weight_clip_max, noise_sigma=args.noise_sigma,
         no_extra_data=args.no_extra_data, loss_all_steps=args.loss_all_steps, bptt=args.bptt)
