"""Entrena la dinamica discreta (VQ) desde cero sobre indices precomputados. Cross-entropy
por celda espacial en vez de MSE -- ver dynamics_vq.py."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from autoencoder_vq import AutoencoderVQ
from data import RAW_DIRS
from dynamics_vq import DynamicsVQ
from latent_data import action_weights

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents_vq"
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def list_vq_files(latent_root):
    latent_root = Path(latent_root)
    files = []
    for d in RAW_DIRS:
        files.extend(sorted((latent_root / d).glob("episode_*.npz")))
    return files


def load_vq_episode(path):
    with np.load(path) as z:
        return {"idx": z["idx"], "actions": z["actions"], "level_seed": int(z["level_seed"])}


def split_vq_by_level_seed(files, val_frac=0.15, test_frac=0.15, seed=0):
    episodes = [load_vq_episode(f) for f in files]
    seeds = sorted({e["level_seed"] for e in episodes})
    rng = np.random.RandomState(seed)
    rng.shuffle(seeds)
    n = len(seeds)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    test_seeds = set(seeds[:n_test])
    val_seeds = set(seeds[n_test:n_test + n_val])
    splits = {"train": [], "val": [], "test": []}
    for e in episodes:
        if e["level_seed"] in test_seeds:
            splits["test"].append(e)
        elif e["level_seed"] in val_seeds:
            splits["val"].append(e)
        else:
            splits["train"].append(e)
    return splits


class VQWindowDataset(Dataset):
    def __init__(self, episodes, window=16):
        self.episodes = [e for e in episodes if len(e["actions"]) >= 2]
        self.window = window

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        e = self.episodes[i]
        idx = e["idx"].astype(np.int64)
        a = e["actions"].astype(np.int64)
        t = len(a)
        length = min(self.window + 1, t)
        start = 0 if t <= length else np.random.randint(0, t - length + 1)
        return torch.from_numpy(idx[start:start + length]), torch.from_numpy(a[start:start + length])


def collate_pad_long(batch):
    lens = [idx.shape[0] for idx, _ in batch]
    maxlen = max(lens)
    bsz = len(batch)
    h, w = batch[0][0].shape[1:]
    idx = torch.zeros(bsz, maxlen, h, w, dtype=torch.long)
    a = torch.zeros(bsz, maxlen, dtype=torch.long)
    pad_mask = torch.ones(bsz, maxlen, dtype=torch.bool)
    for i, (idx_i, a_i) in enumerate(batch):
        length = idx_i.shape[0]
        idx[i, :length] = idx_i
        a[i, :length] = a_i
        pad_mask[i, :length] = False
    return idx, a, pad_mask


def masked_ce(logits, idx, pad_mask, num_codes):
    """logits: (B,L,num_codes,16,16). Compara logits[:,:-1] contra idx[:,1:]."""
    b, l = idx.shape[0], idx.shape[1]
    pred = logits[:, :-1].permute(0, 1, 3, 4, 2).reshape(-1, num_codes)  # (B*(L-1)*16*16, K)
    target = idx[:, 1:].reshape(-1)
    err = F.cross_entropy(pred, target, reduction="none").view(b, l - 1, 16, 16)
    mask = (~pad_mask[:, 1:]).float().view(b, l - 1, 1, 1)
    err = err * mask
    return err.sum() / (mask.sum() * 16 * 16).clamp(min=1.0)


def run_epoch(model, ae, loader, device, opt=None):
    training = opt is not None
    model.train(training)
    losses = []
    for idx, a, pad_mask in loader:
        idx, a, pad_mask = idx.to(device), a.to(device), pad_mask.to(device)
        with torch.no_grad():
            z = ae.indices_to_embedding(idx)  # (B,L,C,16,16)
        logits = model(z, a, key_padding_mask=pad_mask)
        loss = masked_ce(logits, idx, pad_mask, model.num_codes)
        if training:
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(loss.item())
    return sum(losses) / max(1, len(losses))


def main(epochs=40, batch_size=32, lr=3e-4, window=16, balance_actions=True, tag="vq"):
    device = get_device()
    print(f"device: {device}  tag: {tag}")

    ae = AutoencoderVQ(latent_channels=4, num_codes=512).to(device)
    ae.load_state_dict(torch.load(CKPT_DIR / "ae_vq_latest.pt", map_location=device))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    files = list_vq_files(LATENT_DIR)
    splits = split_vq_by_level_seed(files)
    train_ds = VQWindowDataset(splits["train"], window=window)
    val_ds = VQWindowDataset(splits["val"], window=window)
    print(f"episodios train: {len(train_ds)}  val: {len(val_ds)}")

    if balance_actions:
        weights = action_weights(train_ds.episodes)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_pad_long)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_pad_long)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_pad_long)

    model = DynamicsVQ(window=window, num_codes=512).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parametros: {n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    t0 = time.time()
    best_val = float("inf")
    for epoch in range(epochs):
        train_loss = run_epoch(model, ae, train_loader, device, opt=opt)
        with torch.no_grad():
            val_loss = run_epoch(model, ae, val_loader, device, opt=None)
        dt = time.time() - t0
        print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  ({dt:.0f}s)")

        ckpt = {"model": model.state_dict(), "window": window, "num_codes": 512}
        torch.save(ckpt, CKPT_DIR / f"dynvq_{tag}_latest.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, CKPT_DIR / f"dynvq_{tag}_best.pt")

    print(f"listo. checkpoint final en {CKPT_DIR / f'dynvq_{tag}_latest.pt'}  (mejor val_loss={best_val:.4f})")


if __name__ == "__main__":
    main()
