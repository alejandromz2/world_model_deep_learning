"""Precomputa latentes del AE (congelado) para todos los episodios y guarda stats de normalización."""

import argparse
from pathlib import Path

import numpy as np
import torch

from autoencoder import Autoencoder
from data import list_episode_files, load_episode, split_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
LATENT_DIR = ROOT / "data" / "latents"
CKPT = ROOT / "checkpoints" / "ae_latest.pt"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def encode_episode(encoder, device, obs, batch_size=256):
    zs = []
    for i in range(0, len(obs), batch_size):
        x = torch.from_numpy(obs[i:i + batch_size].astype(np.float32) / 255.0)
        x = x.permute(0, 3, 1, 2).to(device)
        z = encoder(x)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-missing", action="store_true",
                    help="codificar solo episodios sin latente (p.ej. dirs colab_* nuevos)"
                         + ("" if "vq" in __file__ else "; NO recalcula norm_stats.npz"))
    args = ap.parse_args()
    device = get_device()
    print(f"device: {device}")

    model = Autoencoder(latent_channels=4).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()
    encoder = model.encoder

    files = list_episode_files(RAW_DIR)
    splits, _ = split_by_level_seed(files)
    train_files = {f for _, f in splits["train"]}

    LATENT_DIR.mkdir(exist_ok=True)
    sums = np.zeros(4, dtype=np.float64)
    sqsums = np.zeros(4, dtype=np.float64)
    n = 0

    if args.only_missing:
        files = [f for f in files if not (LATENT_DIR / f.parent.name / f.name).exists()]
        print(f"--only-missing: {len(files)} episodios por codificar")
    for i, f in enumerate(files):
        ep = load_episode(f)
        z = encode_episode(encoder, device, ep["observations"])  # (T, 4, 16, 16) float32

        out_dir = LATENT_DIR / f.parent.name
        out_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            out_dir / f.name,
            z=z.astype(np.float16),
            actions=ep["actions"],
            level_seed=ep["level_seed"],
            episode_length=ep["episode_length"],
        )

        if f in train_files:
            sums += z.sum(axis=(0, 2, 3))
            sqsums += (z.astype(np.float64) ** 2).sum(axis=(0, 2, 3))
            n += z.shape[0] * z.shape[2] * z.shape[3]

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)} episodios codificados")

    if args.only_missing:
        print("listo (norm_stats.npz intacto: los checkpoints existentes dependen de el)")
        return
    mean = sums / n
    var = sqsums / n - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-8))
    np.savez(LATENT_DIR / "norm_stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32))

    print(f"listo. {len(files)} episodios codificados en {LATENT_DIR}")
    print(f"mean={mean}")
    print(f"std={std}")


if __name__ == "__main__":
    main()
