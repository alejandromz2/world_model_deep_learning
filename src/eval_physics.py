"""Evalua la fisica aprendida contra secuencias REALES de procgen (record_physics_probes.py):
mismo contexto real (16 frames), mismas acciones; se compara el rollout del modelo con lo
que realmente paso, por escenario (salto sostenido, salto unico, izquierda, ...).

Metricas (MSE latente normalizado vs real) promediadas en tramos de pasos 1-8, 9-16, 17-31.
"vuelta al suelo" (solo salto_tap): MSE en los ultimos 8 pasos, donde el personaje real ya
aterrizo y esta quieto -- un modelo que "vuela" o no cae queda lejos.

Uso: python src/eval_physics.py b1_big b1_big_rollout_ft_plain [--strips]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from autoencoder import Autoencoder
from eval_action_buckets import CKPT_DIR, ROOT, get_device, load
from dynamics_diffusion import sample_next_frame

CTX = 16
PROBES = ROOT / "data" / "probes" / "physics_probes.npz"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--strips", action="store_true")
    args = ap.parse_args()
    d = get_device()

    ae = Autoencoder(latent_channels=4).to(d)
    ae.load_state_dict(torch.load(CKPT_DIR / "ae_latest.pt", map_location=d, weights_only=False))
    ae.eval()

    pr = np.load(PROBES)
    obs, acts, scen = pr["obs"], pr["actions"].astype(np.int64), pr["scenario"]
    n, T = obs.shape[:2]
    x = torch.from_numpy(obs.reshape(n * T, 64, 64, 3).astype(np.float32) / 255).permute(0, 3, 1, 2)
    z = torch.cat([ae.encoder(x[i:i + 512].to(d)) for i in range(0, len(x), 512)]).view(n, T, 4, 16, 16)
    a = torch.from_numpy(acts).to(d)

    real_rows = {}
    for tag in args.tags:
        m, mean, std, window, sv = load(tag, d)
        zn = (z - mean) / std
        sigma = torch.full((n,), sv, device=d)
        torch.manual_seed(0)
        ctx = zn[:, :CTX]
        errs, preds = [], []
        for t in range(CTX, T):
            zc, ac = ctx[:, -(window + 1):], a[:, t - ctx.shape[1]:t][:, -(window + 1):]
            zh = (sample_next_frame(m, zc, ac, d, sigma=sigma, n_steps=8) if m.is_diffusion
                  else m(zc, ac, sigma=sigma,
                         **({"anchor": zn[:, CTX - 1]} if getattr(m, "n_anchor", 0) else {}))[:, -1])
            errs.append(((zh - zn[:, t]) ** 2).mean((1, 2, 3)))
            preds.append(zh)
            ctx = torch.cat([ctx, zh.unsqueeze(1)], 1)
        e = torch.stack(errs, 1).cpu().numpy()  # (n, T-CTX)

        print(f"\n== {tag} ==   MSE vs real, pasos 1-8 / 9-16 / 17-{T - CTX}")
        for s in dict.fromkeys(scen):
            k = scen == s
            r = e[k]
            extra = f"   vuelta al suelo: {r[:, -8:].mean():.3f}" if s == "salto_tap" else ""
            print(f"  {s:24s} {r[:, :8].mean():.3f} / {r[:, 8:16].mean():.3f} / {r[:, 16:].mean():.3f}"
                  f"   (n={k.sum()}){extra}")

        if args.strips:
            i = int(np.where(scen == "salto_sostenido")[0][0])
            steps = list(range(0, T - CTX, 3))
            P = torch.stack(preds, 1)[i, steps] * std[0] + mean[0]
            row = ae.decoder(P).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            real_rows["real"] = obs[i, [CTX + s for s in steps]] / 255.0
            real_rows[tag] = row

    if args.strips:
        from PIL import Image
        img = np.concatenate([np.concatenate(list(r), 1) for r in real_rows.values()], 0)
        out = ROOT / "samples" / "fisica_salto_sostenido.png"
        Image.fromarray((img * 255).astype(np.uint8)).resize(
            (img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(out)
        print(f"\ntira: {out}  (filas: {', '.join(real_rows)})")


if __name__ == "__main__":
    main()
