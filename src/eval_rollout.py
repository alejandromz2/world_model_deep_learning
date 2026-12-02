"""Verificación rápida (sin pygame): rollout autorregresivo con la dinámica B1 y
guarda tiras de frames para inspección visual -- colapso, drift y respuesta a la acción."""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from autoencoder import Autoencoder
from dynamics import Dynamics
from latent_data import list_latent_files, split_latents_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "samples"

CONTEXT_LEN = 16
N_STEPS = 48
INFER_SIGMA = 0.15


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def rollout(model, decoder, z_ctx, a_ctx, window, actions_future, mean, std, sigma_val=0.0):
    """z_ctx/a_ctx: contexto inicial normalizado. actions_future: lista de acciones a aplicar."""
    sigma = torch.tensor([sigma_val], device=z_ctx.device)
    frames = []
    for a in actions_future:
        a_ctx = a_ctx.clone()
        a_ctx[:, -1] = a
        z_in = z_ctx[:, -(window + 1):]
        a_in = a_ctx[:, -(window + 1):]
        z_hat = model(z_in, a_in, sigma=sigma)[:, -1]

        z_ctx = torch.cat([z_ctx, z_hat.unsqueeze(1)], dim=1)[:, -(window + 1):]
        a_ctx = torch.cat([a_ctx, torch.zeros_like(a_ctx[:, :1])], dim=1)[:, -(window + 1):]

        z_denorm = z_hat * std[:, 0] + mean[:, 0]
        x = decoder(z_denorm)[0].clamp(0, 1).cpu()
        frames.append(x)
    return frames


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "b1_nonoise"
    device = get_device()
    print(f"device: {device}  tag: {tag}")

    ae = Autoencoder(latent_channels=4).to(device)
    ae.load_state_dict(torch.load(CKPT_DIR / "ae_latest.pt", map_location=device, weights_only=False))
    ae.eval()

    ckpt = torch.load(CKPT_DIR / f"dyn_{tag}_latest.pt", map_location=device, weights_only=False)
    window = ckpt["window"]
    mean = torch.tensor(ckpt["mean"], device=device).view(1, 1, 4, 1, 1)
    std = torch.tensor(ckpt["std"], device=device).view(1, 1, 4, 1, 1)
    model = Dynamics(window=window, d_model=ckpt.get("d_model", 512),
                      n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sigma_val = INFER_SIGMA if ckpt.get("context_noise") else 0.0

    files = list_latent_files(LATENT_DIR)
    splits = split_latents_by_level_seed(files)
    test_eps = [e for e in splits["test"] if len(e["actions"]) >= CONTEXT_LEN]
    ep = test_eps[0]
    print(f"episodio de test: level_seed={ep['level_seed']}  len={len(ep['actions'])}")

    z_real = torch.from_numpy(ep["z"][:CONTEXT_LEN].astype(np.float32)).to(device)
    a_real = torch.from_numpy(ep["actions"][:CONTEXT_LEN].astype(np.int64)).to(device)
    z_ctx0 = (z_real.unsqueeze(0) - mean[:, 0]) / std[:, 0]
    a_ctx0 = a_real.unsqueeze(0)

    # (a) teacher-forced 1 paso vs (b) rollout autónomo con las MISMAS acciones del episodio real
    true_actions = ep["actions"][CONTEXT_LEN:CONTEXT_LEN + N_STEPS].tolist()
    if len(true_actions) < N_STEPS:
        true_actions += [4] * (N_STEPS - len(true_actions))  # NOOP de relleno si el episodio es corto
    frames_autonomo = rollout(model, ae.decoder, z_ctx0, a_ctx0, window, true_actions, mean, std, sigma_val)

    grid = torch.stack(frames_autonomo[::4][:12])  # 1 de cada 4 pasos, hasta 12
    save_image(grid, OUT_DIR / f"dyn_{tag}_rollout_autonomo.png", nrow=6)
    print(f"guardado: {OUT_DIR / f'dyn_{tag}_rollout_autonomo.png'}")

    # (c) respuesta a la acción: mismo contexto, 3 secuencias de acción puras
    for name, act in [("izquierda", 1), ("derecha", 7), ("salto", 5)]:
        frames = rollout(model, ae.decoder, z_ctx0, a_ctx0, window, [act] * 16, mean, std, sigma_val)
        grid = torch.stack(frames[::2])  # 8 frames
        save_image(grid, OUT_DIR / f"dyn_{tag}_accion_{name}.png", nrow=8)
        print(f"guardado: {OUT_DIR / f'dyn_{tag}_accion_{name}.png'}")

    print("listo.")


if __name__ == "__main__":
    main()
