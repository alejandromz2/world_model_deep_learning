"""Dataset de ventanas de latentes precomputados (etapa 2), sin cruzar fronteras de episodio."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data import BASE_DIRS, RAW_DIRS, assign_seed_splits


def list_latent_files(latent_root):
    latent_root = Path(latent_root)
    files = []
    for d in RAW_DIRS:
        files.extend(sorted((latent_root / d).glob("episode_*.npz")))
    return files


def load_latent_episode(path):
    with np.load(path) as z:
        return {
            "z": z["z"],  # (T, 4, 16, 16) float16
            "actions": z["actions"],
            "level_seed": int(z["level_seed"]),
            "source_dir": Path(path).parent.name,
        }


def split_latents_by_level_seed(files, val_frac=0.15, test_frac=0.15, seed=0):
    """Mismo criterio que data.split_by_level_seed: seeds completos a cada split."""
    episodes = [load_latent_episode(f) for f in files]
    base = {e["level_seed"] for e in episodes if e["source_dir"] in BASE_DIRS}
    extra = {e["level_seed"] for e in episodes if e["source_dir"] not in BASE_DIRS}
    _, val_seeds, test_seeds = assign_seed_splits(base, extra, val_frac, test_frac, seed)

    splits = {"train": [], "val": [], "test": []}
    for e in episodes:
        if e["level_seed"] in test_seeds:
            splits["test"].append(e)
        elif e["level_seed"] in val_seeds:
            splits["val"].append(e)
        else:
            splits["train"].append(e)
    return splits


class LatentWindowDataset(Dataset):
    """Una ventana (hasta window+1 frames) por episodio y por __getitem__.

    Si el episodio es más largo que window+1, se muestrea un offset aleatorio
    en cada acceso (equivale a aumentar el dataset por época).
    """

    def __init__(self, episodes, mean, std, window=16, anchor_max_lag=None):
        """anchor_max_lag: si no es None, cada item devuelve ademas un frame ancla REAL
        tomado entre 0 y anchor_max_lag pasos antes del inicio de la ventana (ver
        Dynamics(n_anchor=1)). Asi el modelo aprende a usar anclas de distinta antiguedad,
        como en inferencia, donde el ancla queda fija mientras el rollout avanza."""
        self.episodes = [e for e in episodes if len(e["actions"]) >= 2]
        self.window = window
        self.anchor_max_lag = anchor_max_lag
        self.mean = mean.reshape(1, 4, 1, 1).astype(np.float32)
        self.std = std.reshape(1, 4, 1, 1).astype(np.float32)

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        e = self.episodes[idx]
        z = e["z"].astype(np.float32)
        a = e["actions"].astype(np.int64)
        t = len(a)
        length = min(self.window + 1, t)
        start = 0 if t <= length else np.random.randint(0, t - length + 1)
        anchor = None
        if self.anchor_max_lag is not None:
            anchor = z[max(0, start - np.random.randint(0, self.anchor_max_lag + 1))]
            anchor = (anchor - self.mean[0]) / self.std[0]
        z = z[start:start + length]
        a = a[start:start + length]
        z = (z - self.mean) / self.std
        if anchor is not None:
            return torch.from_numpy(z), torch.from_numpy(a), torch.from_numpy(anchor)
        return torch.from_numpy(z), torch.from_numpy(a)


def action_weights(episodes, n_actions=15, eps=1.0):
    """Peso por episodio = suma de 1/frecuencia_global de cada acción presente.

    Usado con WeightedRandomSampler para sobremuestrear episodios que contienen
    acciones raras (p. ej. LEFT, UP) -- mitigación del desbalance de acciones de la
    sección 4/riesgos de propuesta_world_model_coinrun.html, sin grabar datos nuevos.
    """
    hist = np.zeros(n_actions, dtype=np.float64)
    for e in episodes:
        hist += np.bincount(e["actions"], minlength=n_actions)
    inv_freq = 1.0 / (hist + eps)

    weights = np.zeros(len(episodes), dtype=np.float64)
    for i, e in enumerate(episodes):
        present = np.unique(e["actions"])
        weights[i] = inv_freq[present].sum()
    return weights / weights.mean()


def action_loss_weights(episodes, n_actions=15, eps=1.0, power=0.5, clip_max=10.0):
    """Peso por acción = (frecuencia_max / frecuencia_accion) ** power, para ponderar la
    pérdida por-frame según qué acción causa esa transición -- a diferencia de
    action_weights (que sobremuestrea episodios enteros), esto sube el peso de CADA frame
    con acción rara dentro de la ventana, en vez de depender de que la ventana muestreada
    caiga sobre uno.

    La acción más frecuente (normalmente RIGHT) siempre queda en peso 1.0 -- a diferencia
    de una version anterior que normalizaba a media 1 sobre las 15 clases nominales, lo que
    hundía el peso de RIGHT a ~0 y le quitaba casi toda señal de gradiente (eso
    desestabilizó el rollout en una prueba anterior, ver conversación). `power<1` amortigua
    el desbalance real (que puede ser de >100x) para que acciones rarísimas no dominen la
    pérdida por completo; `clip_max` acota el techo para evitar inestabilidad."""
    hist = np.zeros(n_actions, dtype=np.float64)
    for e in episodes:
        hist += np.bincount(e["actions"], minlength=n_actions)
    max_freq = hist.max()
    w = (max_freq / (hist + eps)) ** power
    if clip_max is not None:
        w = np.minimum(w, clip_max)
    return torch.tensor(w, dtype=torch.float32)


def collate_pad(batch):
    """Pad a la derecha hasta la secuencia más larga del batch; devuelve máscara de padding."""
    lens = [item[0].shape[0] for item in batch]
    maxlen = max(lens)
    bsz = len(batch)
    z0 = batch[0][0]
    z = torch.zeros(bsz, maxlen, *z0.shape[1:], dtype=z0.dtype)
    a = torch.zeros(bsz, maxlen, dtype=torch.long)
    pad_mask = torch.ones(bsz, maxlen, dtype=torch.bool)  # True = posición de padding
    for i, item in enumerate(batch):
        zi, ai = item[0], item[1]
        length = zi.shape[0]
        z[i, :length] = zi
        a[i, :length] = ai
        pad_mask[i, :length] = False
    if len(batch[0]) == 3:  # con frame ancla
        return z, a, pad_mask, torch.stack([item[2] for item in batch])
    return z, a, pad_mask
