"""Carga de episodios CoinRun grabados con record.py, split por level_seed y dataset de ventanas."""

import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Dirs humanos originales: su asignacion train/val/test NO debe cambiar al agregar datos
# nuevos (los checkpoints existentes se entrenaron con ese split).
BASE_DIRS = [
    "prime_session1", "prime_session2", "tengosueno_easy1", "tengosueno_easy2",
    "tengosueno_hard1", "tengosueno_hard2",
]
EXTRA_PREFIX = "colab_"  # grabaciones scripted de record_scripted.py, autodescubiertas
_RAW_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIRS = BASE_DIRS + sorted(
    p.name for p in _RAW_ROOT.glob(EXTRA_PREFIX + "*") if p.is_dir()
) if _RAW_ROOT.exists() else list(BASE_DIRS)


def assign_seed_splits(base_seeds, extra_seeds, val_frac=0.15, test_frac=0.15, seed=0):
    """base_seeds: mismo shuffle que antes (split historico intacto). extra_seeds (solo los
    que no estan en base): asignacion estable por hash, independiente de cuantos haya."""
    seeds = sorted(base_seeds)
    rng = np.random.RandomState(seed)
    rng.shuffle(seeds)
    n = len(seeds)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    test = set(seeds[:n_test])
    val = set(seeds[n_test:n_test + n_val])
    train = set(seeds[n_test + n_val:])
    for s in sorted(set(extra_seeds) - set(base_seeds)):
        u = (zlib.crc32(str(s).encode()) % 10000) / 10000.0
        (test if u < test_frac else val if u < test_frac + val_frac else train).add(s)
    return train, val, test


def list_episode_files(data_root):
    data_root = Path(data_root)
    files = []
    for d in RAW_DIRS:
        files.extend(sorted((data_root / d).glob("episode_*.npz")))
    return files


def load_episode(path):
    with np.load(path) as z:
        return {
            "observations": z["observations"],  # (T, 64, 64, 3) uint8
            "actions": z["actions"],             # (T,) uint8
            "level_seed": int(z["level_seed"]),
            "episode_length": int(z["episode_length"]),
        }


def split_by_level_seed(files, val_frac=0.15, test_frac=0.15, seed=0):
    """Agrupa episodios por level_seed y reparte seeds completos entre train/val/test."""
    episodes = [load_episode(f) for f in files]
    base = {e["level_seed"] for e, f in zip(episodes, files) if Path(f).parent.name in BASE_DIRS}
    extra = {e["level_seed"] for e, f in zip(episodes, files) if Path(f).parent.name not in BASE_DIRS}
    train_seeds, val_seeds, test_seeds = assign_seed_splits(base, extra, val_frac, test_frac, seed)

    splits = {"train": [], "val": [], "test": []}
    for e, f in zip(episodes, files):
        if e["level_seed"] in train_seeds:
            splits["train"].append((e, f))
        elif e["level_seed"] in val_seeds:
            splits["val"].append((e, f))
        else:
            splits["test"].append((e, f))
    return splits, {"train": train_seeds, "val": val_seeds, "test": test_seeds}


def action_histogram(files):
    counts = np.zeros(15, dtype=np.int64)
    for f in files:
        with np.load(f) as z:
            a = z["actions"]
            counts += np.bincount(a, minlength=15)
    return counts


class FrameDataset(Dataset):
    """Frames individuales (para entrenar el autoencoder, etapa 1)."""

    def __init__(self, episode_entries):
        self.frames = []
        for e, _ in episode_entries:
            obs = e["observations"]
            for t in range(obs.shape[0]):
                self.frames.append(obs[t])
        self.frames = np.stack(self.frames, axis=0) if self.frames else np.zeros((0, 64, 64, 3), dtype=np.uint8)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        x = self.frames[idx].astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1)  # (3, 64, 64)
        return x


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "data" / "raw"
    files = list_episode_files(root)
    print(f"episodios totales: {len(files)}")

    splits, seeds = split_by_level_seed(files)
    for name in ("train", "val", "test"):
        print(f"{name}: {len(splits[name])} episodios, {len(seeds[name])} level_seeds")

    hist = action_histogram(files)
    combos = [
        "LEFT+DOWN", "LEFT", "LEFT+UP", "DOWN", "NOOP", "UP",
        "RIGHT+DOWN", "RIGHT", "RIGHT+UP", "D", "A", "W", "S", "Q", "E",
    ]
    total = hist.sum()
    print("\ndistribución de acciones:")
    for i, c in enumerate(hist):
        print(f"  {i:2d} {combos[i]:10s} {c:6d}  ({100*c/total:5.1f}%)")
