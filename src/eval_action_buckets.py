"""Compara checkpoints de dinamica en rollouts autonomos de 8 pasos con acciones reales,
separando el error por fuente del test (humano vs scripted) y por tipo de ventana
(contiene salto / contiene retroceso / solo avance-quieto).

Pregunta que responde: agregar datos scripted cargados de salto/retroceso, ¿mejora la
prediccion de esas acciones sobre test HUMANO (el unico comparable con modelos viejos)?

Soporta checkpoints deterministas (dynamics.py) y de difusion (dynamics_diffusion.py,
muestreo DDIM). Como el MSE favorece a quien predice la MEDIA (una muestra correcta de
difusion tiene ~2x el MSE esperado), tambien reporta, en pixeles al paso k=K:
  nitidez = energia de gradiente espacial de la prediccion / la del frame real (1 = igual de nitido)
  colapso = % de frames predichos casi planos (std de pixel < 0.02)

Uso: python src/eval_action_buckets.py [--k 8] [--save-strips] b1_big b1_diffusion
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from data import BASE_DIRS
from autoencoder import Autoencoder
from dynamics import Dynamics
from dynamics_diffusion import DiffusionDynamics, sample_next_frame
from latent_data import list_latent_files, split_latents_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"
CTX, BS = 16, 256
K = STRIDE = 8
INFER_SIGMA = 0.15  # sigma de condicionamiento para modelos con context_noise
INJECT = False      # True = modo demo: ademas se inyecta ruido real INFER_SIGMA al contexto en cada paso
JUMP, LEFT = {2, 5, 8}, {1, 2}


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(tag, device):
    c = torch.load(CKPT_DIR / f"dyn_{tag}_best.pt", map_location=device, weights_only=False)
    kw = dict(window=c["window"], d_model=c.get("d_model", 512), n_layers=c.get("n_layers", 4),
              n_heads=c.get("n_heads", 8))
    n_anchor = c.get("n_anchor", 0)
    if "diffusion" in tag:
        m = DiffusionDynamics(head=c.get("head", "concat"), param=c.get("param", "eps"), **kw).to(device)
        m.is_diffusion = True
    else:
        m = Dynamics(n_anchor=n_anchor, **kw).to(device)
        m.is_diffusion = False
    m.load_state_dict(c["model"])
    m.eval()
    mean = torch.tensor(c["mean"], device=device).view(1, 1, 4, 1, 1)
    std = torch.tensor(c["std"], device=device).view(1, 1, 4, 1, 1)
    return m, mean, std, c["window"], (INFER_SIGMA if c.get("context_noise") else 0.0)


def windows(eps):
    """(z (N, CTX+K, 4,16,16), a (N, CTX+K), bucket)"""
    zs, as_, bk = [], [], []
    for e in eps:
        T = len(e["actions"])
        for s in range(CTX, T - K + 1, STRIDE):
            zs.append(e["z"][s - CTX:s + K].astype(np.float32))
            as_.append(e["actions"][s - CTX:s + K].astype(np.int64))
            fut = set(as_[-1][CTX - 1:CTX - 1 + K].tolist())  # acciones que generan los K frames
            bk.append("salto" if fut & JUMP else "retroceso" if fut & LEFT else "avance/quieto")
    return np.stack(zs), np.stack(as_), np.array(bk)


@torch.no_grad()
def rollout_err(model, mean, std, window, sigma_val, z, a, device, decoder=None):
    """MSE latente (normalizado) por paso k=1..K, rollout autonomo. -> (N, K)
    Con decoder: devuelve ademas (nitidez (N,), colapso (N,), pred_k (N,3,64,64), real_k)."""
    out, sharp, flat, xs = [], [], [], []
    torch.manual_seed(0)
    for i in range(0, len(z), BS):
        zb = (torch.from_numpy(z[i:i + BS]).to(device) - mean) / std
        ab = torch.from_numpy(a[i:i + BS]).to(device)
        sigma = torch.full((len(zb),), sigma_val, device=device)
        ctx = zb[:, :CTX]
        errs = []
        for k in range(K):
            t = CTX + k  # frame a predecir; lo genera a[t-1]
            a_in = ab[:, t - ctx.shape[1]:t]
            zc, ac = ctx[:, -(window + 1):], a_in[:, -(window + 1):]
            if INJECT and sigma_val > 0:
                zc = zc + sigma_val * torch.randn_like(zc)
            if model.is_diffusion:
                z_hat = sample_next_frame(model, zc, ac, device, sigma=sigma, n_steps=8)
            else:
                anc = {"anchor": zb[:, CTX - 1]} if getattr(model, "n_anchor", 0) else {}  # ultimo frame real
                z_hat = model(zc, ac, sigma=sigma, **anc)[:, -1]
            errs.append(((z_hat - zb[:, t]) ** 2).mean(dim=(1, 2, 3)))
            ctx = torch.cat([ctx, z_hat.unsqueeze(1)], dim=1)
        out.append(torch.stack(errs, 1).cpu().numpy())
        if decoder is not None:
            xp = decoder(z_hat * std[:, 0] + mean[:, 0]).clamp(0, 1)
            xr = decoder(zb[:, CTX + K - 1] * std[:, 0] + mean[:, 0]).clamp(0, 1)
            sharp.append((grad_energy(xp) / grad_energy(xr).clamp(min=1e-6)).cpu().numpy())
            flat.append((xp.flatten(2).std(-1).mean(1) < 0.02).float().cpu().numpy())
            xs.append((xp[:4].cpu().numpy(), xr[:4].cpu().numpy()))
    if decoder is None:
        return np.concatenate(out)
    return np.concatenate(out), np.concatenate(sharp), np.concatenate(flat), xs


def grad_energy(x):
    return ((x[..., 1:, :] - x[..., :-1, :]).abs().mean((1, 2, 3))
            + (x[..., :, 1:] - x[..., :, :-1]).abs().mean((1, 2, 3)))


def main():
    global K, STRIDE, INFER_SIGMA, INJECT
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--save-strips", action="store_true")
    ap.add_argument("--infer-sigma", type=float, default=0.15)
    ap.add_argument("--inject-noise", action="store_true", help="modo demo_pygame (INFER_SIGMA=0.08 alli)")
    args = ap.parse_args()
    K = STRIDE = args.k
    INFER_SIGMA, INJECT = args.infer_sigma, args.inject_noise
    tags = args.tags
    device = get_device()
    ae = Autoencoder(latent_channels=4).to(device)
    ae.load_state_dict(torch.load(CKPT_DIR / "ae_latest.pt", map_location=device, weights_only=False))
    ae.eval()
    test = split_latents_by_level_seed(list_latent_files(LATENT_DIR))["test"]
    groups = {
        "humano": [e for e in test if e["source_dir"] in BASE_DIRS],
        "scripted": [e for e in test if e["source_dir"] not in BASE_DIRS],
    }
    data = {g: windows(eps) for g, eps in groups.items() if eps}
    for g, (_, _, b) in data.items():
        print(f"test {g}: {len(groups[g])} episodios, {len(b)} ventanas "
              + str({k: int((b == k).sum()) for k in ("salto", "retroceso", "avance/quieto")}))

    for tag in tags:
        model, mean, std, window, sv = load(tag, device)
        ks = sorted({1, max(1, K // 2), K})
        print(f"\n== {tag} ==   MSE latente k={ks}  | nitidez, colapso @k={K}")
        for g, (z, a, b) in data.items():
            e, sh, fl, xs = rollout_err(model, mean, std, window, sv, z, a, device, decoder=ae.decoder)
            for bucket in ("todo", "salto", "retroceso", "avance/quieto"):
                m = np.ones(len(b), bool) if bucket == "todo" else b == bucket
                if m.any():
                    r = e[m].mean(0)
                    mse = " / ".join(f"{r[k - 1]:.4f}" for k in ks)
                    print(f"  {g:9s} {bucket:14s} {mse}  | {sh[m].mean():.2f}  {100 * fl[m].mean():4.1f}%   (n={m.sum()})")
            if args.save_strips:
                save_strip(xs, ROOT / "samples" / f"eval_k{K}_{tag}_{g}.png")


def save_strip(xs, path):
    """Fila de arriba: predicciones a k=K; abajo: frames reales (primeros batches)."""
    from PIL import Image
    pred = np.concatenate([p for p, _ in xs[:3]])[:12]
    real = np.concatenate([r for _, r in xs[:3]])[:12]
    rows = [np.concatenate(list(x.transpose(0, 2, 3, 1)), 1) for x in (pred, real)]
    img = (np.concatenate(rows, 0) * 255).astype(np.uint8)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(path)


if __name__ == "__main__":
    main()
