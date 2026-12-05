"""Graba secuencias REALES de CoinRun para probar la fisica aprendida por el world model:
mismo nivel y mismo contexto inicial, distintos escenarios de accion sostenida.

Contexto (15 pasos): RIGHT x11 + NOOP x4 (termina quieto en el suelo).
Escenarios (32 pasos): salto sostenido, derecha+salto sostenido, izquierda sostenida,
salto unico (tap), derecha sostenida y quieto (NOOP).

Corre en el venv de procgen (x86_64/Rosetta o Colab), solo numpy + procgen:
    .venv_procgen/bin/python src/record_physics_probes.py --levels 40
Salida: data/probes/physics_probes.npz
    obs (N, 47, 64, 64, 3) uint8, actions (N, 47) uint8, scenario (N,) str, level (N,) int
    obs[t] es el estado ANTES de actions[t]; el escenario empieza en actions[15].
"""
import argparse
from pathlib import Path

import numpy as np
from procgen import ProcgenGym3Env

LEFT, LEFT_UP, NOOP, UP, RIGHT, RIGHT_UP = 1, 2, 4, 5, 7, 8
CTX_ACTIONS = [RIGHT] * 11 + [NOOP] * 4
HORIZON = 32
SCENARIOS = {
    "salto_sostenido": [UP] * HORIZON,
    "derecha_salto_sostenido": [RIGHT_UP] * HORIZON,
    "izquierda_sostenida": [LEFT] * HORIZON,
    "salto_tap": [UP] + [NOOP] * (HORIZON - 1),
    "derecha_sostenida": [RIGHT] * HORIZON,
    "quieto": [NOOP] * HORIZON,  # escena real inmovil: mide si el modelo la sostiene o la erosiona
}


def run(level, actions, difficulty):
    env = ProcgenGym3Env(num=1, env_name="coinrun", distribution_mode=difficulty,
                         num_levels=1, start_level=level, center_agent=True,
                         use_backgrounds=True, restrict_themes=False,
                         use_monochrome_assets=False, paint_vel_info=False)
    _, obs, _ = env.observe()
    frames = [obs["rgb"][0].copy()]
    for a in actions[:-1]:
        env.act(np.array([a], dtype=np.int32))
        _, obs, first = env.observe()
        if first[0]:
            return None  # murio o termino el nivel: secuencia invalida
        frames.append(obs["rgb"][0].copy())
    return np.stack(frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--levels", type=int, default=40)
    p.add_argument("--start", type=int, default=100_000)  # lejos de seeds tipicos
    p.add_argument("--difficulty", default="easy")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "probes"))
    args = p.parse_args()

    obs, acts, scen, levels = [], [], [], []
    for lv in range(args.start, args.start + args.levels):
        for name, seq in SCENARIOS.items():
            actions = CTX_ACTIONS + seq
            frames = run(lv, actions, args.difficulty)
            if frames is None:
                continue
            obs.append(frames)
            acts.append(np.array(actions, dtype=np.uint8))
            scen.append(name)
            levels.append(lv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "physics_probes.npz", obs=np.stack(obs), actions=np.stack(acts),
                        scenario=np.array(scen), level=np.array(levels))
    print(f"{len(obs)} secuencias -> {out / 'physics_probes.npz'}")
    for name in SCENARIOS:
        print(f"  {name}: {sum(s == name for s in scen)}")


if __name__ == "__main__":
    main()
