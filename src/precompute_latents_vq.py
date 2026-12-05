"""Precomputa indices discretos del VQ-VAE (congelado) para todos los episodios."""

import argparse
from pathlib import Path

import numpy as np
import torch

from autoencoder_vq import AutoencoderVQ
from data import list_episode_files, load_episode, split_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
LATENT_DIR = ROOT / "data" / "latents_vq"
CKPT = ROOT / "checkpoints" / "ae_vq_latest.pt"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def encode_episode(model, device, obs, batch_size=256):
    idxs = []
    for i in range(0, len(obs), batch_size):
        x = torch.from_numpy(obs[i:i + batch_size].astype(np.float32) / 255.0)
        x = x.permute(0, 3, 1, 2).to(device)
        idx = model.encode_to_indices(x)  # (B, 16, 16) long
        idxs.append(idx.cpu().numpy())
    return np.concatenate(idxs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-missing", action="store_true",
                    help="codificar solo episodios sin latente (p.ej. dirs colab_* nuevos)"
                         + ("" if "vq" in __file__ else "; NO recalcula norm_stats.npz"))
    args = ap.parse_args()
    device = get_device()
    print(f"device: {device}")

    model = AutoencoderVQ(latent_channels=4, num_codes=512).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    files = list_episode_files(RAW_DIR)
    splits, _ = split_by_level_seed(files)

    LATENT_DIR.mkdir(exist_ok=True)
    if args.only_missing:
        files = [f for f in files if not (LATENT_DIR / f.parent.name / f.name).exists()]
        print(f"--only-missing: {len(files)} episodios por codificar")
    for i, f in enumerate(files):
        ep = load_episode(f)
        idx = encode_episode(model, device, ep["observations"])  # (T, 16, 16) int

        out_dir = LATENT_DIR / f.parent.name
        out_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            out_dir / f.name,
            idx=idx.astype(np.int16),
            actions=ep["actions"],
            level_seed=ep["level_seed"],
            episode_length=ep["episode_length"],
        )

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)} episodios codificados")

    print(f"listo. {len(files)} episodios codificados en {LATENT_DIR}")


if __name__ == "__main__":
    main()
