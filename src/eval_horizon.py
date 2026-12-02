"""Evaluación cuantitativa (sección 5 de la propuesta):
  - error (MSE en latente) vs. horizonte k = 1,2,4,8,16,32 (rollout autónomo, acciones reales de test)
  - % de frames "colapsados" (varianza de píxel muy baja) en un rollout largo
  - comparación controlada: ruido de contexto sí (b1_noise) vs no (b1_nonoise)
"""

from pathlib import Path

import numpy as np
import torch

from autoencoder import Autoencoder
from dynamics import Dynamics
from latent_data import list_latent_files, split_latents_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"

CONTEXT_LEN = 16
HORIZONS = [1, 2, 4, 8, 16, 32]
LONG_ROLLOUT = 48       # pasos para % de colapso (limitado por la longitud de los episodios de test)
COLLAPSE_STD_THRESH = 0.02  # desviación estándar de píxel por debajo de esto = frame "plano"
INFER_SIGMA = 0.15      # sigma fijo bajo en inferencia para los modelos entrenados con ruido


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(tag, device):
    ckpt = torch.load(CKPT_DIR / f"dyn_{tag}_latest.pt", map_location=device, weights_only=False)
    window = ckpt["window"]
    mean = torch.tensor(ckpt["mean"], device=device).view(1, 1, 4, 1, 1)
    std = torch.tensor(ckpt["std"], device=device).view(1, 1, 4, 1, 1)
    model = Dynamics(window=window, d_model=ckpt.get("d_model", 512),
                      n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sigma_val = INFER_SIGMA if ckpt.get("context_noise") else 0.0
    return model, mean, std, window, sigma_val


@torch.no_grad()
def rollout_errors(model, decoder, mean, std, window, sigma_val, ep, device, n_steps):
    """Devuelve lista de (mse_latente, psnr_pixel) por paso k=1..n_steps, y la serie de frames decodificados."""
    z_real_full = torch.from_numpy(ep["z"].astype(np.float32)).to(device)
    a_real_full = torch.from_numpy(ep["actions"].astype(np.int64)).to(device)

    z_ctx = (z_real_full[:CONTEXT_LEN].unsqueeze(0) - mean[:, 0]) / std[:, 0]
    a_ctx = a_real_full[:CONTEXT_LEN].unsqueeze(0)
    sigma = torch.tensor([sigma_val], device=device)

    results = []
    frames = []
    for k in range(n_steps):
        t = CONTEXT_LEN + k
        if t >= len(a_real_full):
            break
        a_ctx = a_ctx.clone()
        a_ctx[:, -1] = a_real_full[t - 1]  # acción real que lleva al frame t

        z_in = z_ctx[:, -(window + 1):]
        a_in = a_ctx[:, -(window + 1):]
        z_hat = model(z_in, a_in, sigma=sigma)[:, -1]

        z_true_norm = (z_real_full[t] - mean[0, 0]) / std[0, 0]
        mse_lat = ((z_hat[0] - z_true_norm) ** 2).mean().item()

        z_hat_denorm = z_hat * std[:, 0] + mean[:, 0]
        x_hat = decoder(z_hat_denorm)[0].clamp(0, 1).cpu().numpy()

        frames.append(x_hat)
        results.append(mse_lat)

        z_ctx = torch.cat([z_ctx, z_hat.unsqueeze(1)], dim=1)[:, -(window + 1):]
        placeholder = torch.zeros_like(a_ctx[:, :1])
        a_ctx = torch.cat([a_ctx, placeholder], dim=1)[:, -(window + 1):]

    return results, frames


def collapse_fraction(frames):
    if not frames:
        return 0.0
    flat = [f.reshape(f.shape[0], -1).std(axis=1).mean() for f in frames]
    return float(np.mean([s < COLLAPSE_STD_THRESH for s in flat]))


def main():
    device = get_device()
    print(f"device: {device}")

    ae = Autoencoder(latent_channels=4).to(device)
    ae.load_state_dict(torch.load(CKPT_DIR / "ae_latest.pt", map_location=device, weights_only=False))
    ae.eval()

    files = list_latent_files(LATENT_DIR)
    splits = split_latents_by_level_seed(files)
    test_eps = [e for e in splits["test"] if len(e["actions"]) >= CONTEXT_LEN + 4]
    print(f"episodios de test usados: {len(test_eps)}")

    for tag in ["b1_nonoise", "b1_noise", "b1_rollout_ft", "b1_actionw_rollout_ft"]:
        model, mean, std, window, sigma_val = load_model(tag, device)
        print(f"\n== {tag} (sigma inferencia={sigma_val}) ==")

        per_k_errors = {k: [] for k in HORIZONS}
        collapse_fracs = []
        for ep in test_eps:
            n_steps = min(LONG_ROLLOUT, len(ep["actions"]) - CONTEXT_LEN)
            errs, frames = rollout_errors(model, ae.decoder, mean, std, window, sigma_val, ep, device, n_steps)
            for k in HORIZONS:
                if k <= len(errs):
                    per_k_errors[k].append(errs[k - 1])
            collapse_fracs.append(collapse_fraction(frames))

        print("horizonte k -> MSE latente promedio (n episodios con ese horizonte)")
        for k in HORIZONS:
            vals = per_k_errors[k]
            if vals:
                print(f"  k={k:3d}  mse={np.mean(vals):.4f}  (n={len(vals)})")
        print(f"% frames colapsados (rollout de hasta {LONG_ROLLOUT} pasos): {100 * np.mean(collapse_fracs):.1f}%")


if __name__ == "__main__":
    main()
