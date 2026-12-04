"""Aumentacion por espejo horizontal: por cada episodio crudo, genera una copia reflejada
(observaciones invertidas en el eje horizontal, acciones izquierda/derecha intercambiadas).

Un nivel de CoinRun reflejado es una secuencia fisicamente valida -- esto duplica el
dataset y en particular BALANCEA el desbalance LEFT/RIGHT (el problema mas persistente de
toda la sesion), sin necesitar grabar nada nuevo ni instalar procgen.

No ayuda al desbalance de salto (UP), que es simetrico bajo espejo.

Mantiene el mismo level_seed que el episodio original para que el split train/val/test
(que agrupa por level_seed) los deje siempre juntos -- evita fuga de datos entre splits.
"""
from pathlib import Path

import numpy as np

from data import RAW_DIRS

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# indice -> indice espejado. Ver ACTION_NAMES en demo_pygame.py / data.py:
# 0 LEFT+DOWN, 1 LEFT, 2 LEFT+UP, 3 DOWN, 4 NOOP, 5 UP, 6 RIGHT+DOWN, 7 RIGHT, 8 RIGHT+UP,
# 9-14 D/A/W/S/Q/E (sin usar en los datos).
FLIP_ACTION = {0: 6, 6: 0, 1: 7, 7: 1, 2: 8, 8: 2, 3: 3, 4: 4, 5: 5,
               9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14}
FLIP_LUT = np.array([FLIP_ACTION[i] for i in range(15)], dtype=np.uint8)


def mirror_episode(path):
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    data["observations"] = np.flip(data["observations"], axis=2).copy()
    data["actions"] = FLIP_LUT[data["actions"]]
    return data


def main():
    total = 0
    for d in RAW_DIRS:
        dir_path = RAW_DIR / d
        files = sorted(dir_path.glob("episode_*.npz"))
        files = [f for f in files if "_mirror" not in f.stem]  # no espejar un espejo
        for f in files:
            out_path = dir_path / f"{f.stem}_mirror.npz"
            if out_path.exists():
                continue
            mirrored = mirror_episode(f)
            np.savez(out_path, **mirrored)
            total += 1
        print(f"{d}: {len(files)} episodios -> espejados")
    print(f"listo. {total} episodios espejados nuevos.")


if __name__ == "__main__":
    main()
