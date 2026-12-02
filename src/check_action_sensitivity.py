import sys
from pathlib import Path

import numpy as np
import torch

from dynamics import Dynamics
from latent_data import list_latent_files, split_latents_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "b1_rollout_ft"
    device = get_device()
    ckpt = torch.load(CKPT_DIR / f"dyn_{tag}_latest.pt", map_location=device, weights_only=False)
    window = ckpt["window"]
    mean = torch.tensor(ckpt["mean"], device=device).view(1, 1, 4, 1, 1)
    std = torch.tensor(ckpt["std"], device=device).view(1, 1, 4, 1, 1)
    model = Dynamics(window=window, d_model=ckpt.get("d_model", 512),
                      n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sigma_val = 0.15 if ckpt.get("context_noise") else 0.0

    files = list_latent_files(LATENT_DIR)
    splits = split_latents_by_level_seed(files)
    test_eps = [e for e in splits["test"] if len(e["actions"]) >= 16]
    ep = test_eps[0]

    CONTEXT_LEN = 16
    z_real = torch.from_numpy(ep["z"][:CONTEXT_LEN].astype(np.float32)).to(device)
    a_real = torch.from_numpy(ep["actions"][:CONTEXT_LEN].astype(np.int64)).to(device)
    z_ctx0 = (z_real.unsqueeze(0) - mean[:, 0]) / std[:, 0]
    a_ctx0 = a_real.unsqueeze(0)
    sigma = torch.tensor([sigma_val], device=device)

    print(f"tag={tag}  sigma={sigma_val}")
    ACTIONS = {"LEFT": 1, "RIGHT": 7, "UP": 5, "NOOP": 4}
    with torch.no_grad():
        base = None
        for name, act in ACTIONS.items():
            a_ctx = a_ctx0.clone()
            a_ctx[:, -1] = act
            z_hat = model(z_ctx0, a_ctx, sigma=sigma)[:, -1]
            delta = (z_hat - z_ctx0[:, -1]).norm().item()
            print(f"  {name:6s} act={act}  |delta z| = {delta:.4f}")
            if base is None:
                base = z_hat
            else:
                diff = (z_hat - base).norm().item()
                print(f"       vs LEFT, diff z_hat = {diff:.4f}")


if __name__ == "__main__":
    main()
