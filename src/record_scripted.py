"""Graba episodios REALES de CoinRun (procgen) con una politica scripted cargada de
salto y retroceso, sin humano y sin ventana.

Por que: el dataset humano tiene ~14% de saltos y casi nada de retroceso real (el LEFT
que hay viene en gran parte del espejado sintetico). Una politica de "macro-acciones"
(segmentos de accion sostenida de duracion aleatoria) produce transiciones fisicamente
reales para esas acciones, con deriva neta a la derecha para recorrer el nivel entero
(si no, todo el dataset seria el inicio del nivel).

Corre donde procgen tenga wheel: Linux x86_64 (Colab) o macOS via Python x86_64 bajo
Rosetta:
    uv venv -p cpython-3.10-macos-x86_64 .venv_procgen
    VIRTUAL_ENV=.venv_procgen uv pip install "procgen==0.10.7" "numpy<2"
    .venv_procgen/bin/python src/record_scripted.py --steps 200000 --tag v1

Solo necesita numpy + procgen (NO torch), para poder correr en ese venv aislado.

Formato de salida: identico a record.py (episode_NNNNN.npz + session.json), en
data/raw/colab_<tag>_<difficulty>/. data.py descubre automaticamente los dirs colab_*.
Campo extra por episodio: policy (str) = nombre de la politica.
"""
import argparse
import datetime as dt
import json
import platform
import time
from pathlib import Path

import numpy as np
from procgen import ProcgenGym3Env

DATASET_SCHEMA_VERSION = 1

# Indices de accion procgen (ver record.py): 1 LEFT, 2 LEFT+UP, 4 NOOP, 5 UP, 7 RIGHT, 8 RIGHT+UP
LEFT, LEFT_UP, NOOP, UP, RIGHT, RIGHT_UP = 1, 2, 4, 5, 7, 8
STEP_ACTIONS = np.array([LEFT, LEFT_UP, NOOP, UP, RIGHT, RIGHT_UP])

# Macro-acciones: (nombre, accion | None=rafaga, prob, dur_min, dur_max)
# Deriva neta a la derecha (avanzar+saltar_adelante > retroceder+saltar_atras) para que
# el agente recorra el nivel, pero con MUCHO mas salto/retroceso que el dato humano.
MACROS = [
    ("avanzar",          RIGHT,    0.20, 3, 12),
    ("saltar_adelante",  RIGHT_UP, 0.20, 2, 8),
    ("retroceder",       LEFT,     0.15, 3, 12),
    ("saltar_atras",     LEFT_UP,  0.13, 2, 8),
    ("salto_vertical",   UP,       0.10, 1, 6),
    ("quieto",           NOOP,     0.10, 1, 6),
    ("rafaga",           None,     0.12, 3, 10),  # accion distinta cada step: respuesta rapida
]

# v2: agrega tramos LARGOS (>16 pasos = mas que la ventana del modelo) de quietud y de
# accion horizontal sostenida (que suele terminar empujando una pared/caja). Objetivo:
# que el modelo vea escenas que NO cambian durante toda la ventana y aprenda a sostenerlas
# (el dato humano y v1 casi no las tienen -> erosion de escenas estaticas en rollout).
MACROS_V2 = [
    ("avanzar",          RIGHT,    0.18, 3, 12),
    ("saltar_adelante",  RIGHT_UP, 0.15, 2, 8),
    ("retroceder",       LEFT,     0.10, 3, 12),
    ("saltar_atras",     LEFT_UP,  0.08, 2, 8),
    ("salto_vertical",   UP,       0.08, 1, 6),
    ("quieto_largo",     NOOP,     0.14, 16, 48),
    ("empujar_derecha",  RIGHT,    0.12, 16, 40),
    ("empujar_izquierda", LEFT,    0.06, 16, 40),
    ("rafaga",           None,     0.09, 3, 10),
]
POLICIES = {"macro_v1": MACROS, "macro_v2": MACROS_V2}


class MacroPolicy:
    """Una macro-accion activa por env; al terminar su duracion se sortea la siguiente."""

    def __init__(self, n_envs, rng, macros=MACROS):
        self.rng = rng
        self.macros = macros
        p = np.array([m[2] for m in macros])
        self.p = p / p.sum()
        self.macro = np.zeros(n_envs, dtype=np.int64)
        self.left = np.zeros(n_envs, dtype=np.int64)  # steps restantes de la macro actual

    def reset_env(self, i):
        self.left[i] = 0

    def act(self):
        acts = np.empty(len(self.left), dtype=np.int32)
        for i in range(len(self.left)):
            if self.left[i] <= 0:
                m = self.rng.choice(len(self.macros), p=self.p)
                self.macro[i] = m
                self.left[i] = self.rng.integers(self.macros[m][3], self.macros[m][4] + 1)
            a = self.macros[self.macro[i]][1]
            acts[i] = self.rng.choice(STEP_ACTIONS) if a is None else a
            self.left[i] -= 1
        return acts


class VecRecorder:
    """Buffers por env; guarda cada episodio al recibir first=True (mismo criterio que
    record.py: observations[t] es el estado ANTES de actions[t])."""

    def __init__(self, out_dir, n_envs, min_steps, policy_name):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.min_steps = min_steps
        self.policy_name = policy_name
        self.obs = [[] for _ in range(n_envs)]
        self.act = [[] for _ in range(n_envs)]
        self.rew = [[] for _ in range(n_envs)]
        self.seed = [-1] * n_envs
        self.saved = 0
        self.total_steps = 0
        self.records = []

    def begin(self, i, obs_i, seed):
        self.obs[i] = [obs_i.copy()]
        self.act[i] = []
        self.rew[i] = []
        self.seed[i] = seed

    def step(self, i, action, reward, next_obs, first, info):
        self.act[i].append(int(action))
        self.rew[i].append(float(reward))
        if first:
            self.save(i, int(info.get("prev_level_seed", self.seed[i])),
                      bool(info.get("prev_level_complete", 0)), truncated=False)
            self.begin(i, next_obs, int(info.get("level_seed", -1)))
            return True
        self.obs[i].append(next_obs.copy())
        return False

    def save(self, i, level_seed, completed, truncated):
        T = len(self.act[i])
        if T < self.min_steps:
            return
        actions = np.array(self.act[i], dtype=np.uint8)
        rewards = np.array(self.rew[i], dtype=np.float32)
        self.saved += 1
        name = f"episode_{self.saved:05d}.npz"
        np.savez_compressed(
            self.out_dir / name,
            observations=np.stack(self.obs[i][:T]).astype(np.uint8),
            actions=actions,
            rewards=rewards,
            level_seed=np.int32(level_seed),
            completed=np.bool_(completed),
            truncated=np.bool_(truncated),
            episode_length=np.int32(T),
            total_reward=np.float32(rewards.sum()),
            policy=np.str_(self.policy_name),
        )
        self.total_steps += T
        self.records.append({"file": name, "length": T, "total_reward": float(rewards.sum()),
                             "completed": completed, "truncated": truncated,
                             "level_seed": level_seed})

    def summary(self):
        recs = self.records
        wins = sum(r["completed"] for r in recs)
        return {
            "episodes": self.saved,
            "total_steps": self.total_steps,
            "wins": wins,
            "win_rate": wins / max(1, self.saved),
            "avg_episode_length": float(np.mean([r["length"] for r in recs])) if recs else 0.0,
        }


def record(difficulty, steps, n_envs, out_dir, rng, min_steps, rand_seed, policy_name="macro_v1"):
    env_kwargs = dict(
        env_name="coinrun", distribution_mode=difficulty, num_levels=0, start_level=0,
        center_agent=True, use_backgrounds=True, restrict_themes=False,
        use_monochrome_assets=False, paint_vel_info=False, use_generated_assets=False,
        rand_seed=rand_seed,
    )
    env = ProcgenGym3Env(num=n_envs, **env_kwargs)
    macros = POLICIES[policy_name]
    policy = MacroPolicy(n_envs, rng, macros)
    rec = VecRecorder(out_dir, n_envs, min_steps, policy_name=policy_name)

    _, obs, _ = env.observe()
    infos = env.get_info()
    for i in range(n_envs):
        rec.begin(i, obs["rgb"][i], int(infos[i].get("level_seed", -1)))

    t0 = time.time()
    hist = np.zeros(15, dtype=np.int64)
    done_steps = 0
    while done_steps < steps:
        acts = policy.act()
        env.act(acts)
        rew, obs, first = env.observe()
        infos = env.get_info()
        for i in range(n_envs):
            if rec.step(i, acts[i], rew[i], obs["rgb"][i], bool(first[i]), infos[i]):
                policy.reset_env(i)
        np.add.at(hist, acts, 1)
        done_steps += n_envs
        if done_steps % (n_envs * 500) < n_envs:
            s = rec.summary()
            print(f"  [{difficulty}] {done_steps}/{steps} steps  eps={s['episodes']}  "
                  f"win={100*s['win_rate']:.0f}%  {done_steps/(time.time()-t0):.0f} steps/s",
                  flush=True)

    for i in range(n_envs):  # episodios a medio camino: truncados
        rec.save(i, rec.seed[i], completed=False, truncated=True)

    manifest = {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "source": "scripted",
        "policy": policy_name,
        "macros": [{"name": m[0], "action": m[1], "p": float(p), "dur": [m[3], m[4]]}
                   for m, p in zip(macros, policy.p)],
        "env_name": "coinrun",
        "observation_shape": [64, 64, 3],
        "env_kwargs": env_kwargs,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "end_time_iso": dt.datetime.now().isoformat(),
        "action_histogram": hist.tolist(),
        "summary": rec.summary(),
        "episodes": rec.records,
    }
    with open(Path(out_dir) / "session.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--output-root", default=str(Path(__file__).resolve().parent.parent / "data" / "raw"))
    p.add_argument("--tag", default=dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--steps", type=int, default=200_000, help="steps TOTALES (repartidos entre dificultades)")
    p.add_argument("--difficulties", default="easy,hard")
    p.add_argument("--n-envs", type=int, default=32)
    p.add_argument("--min-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="macro_v1", choices=sorted(POLICIES))
    args = p.parse_args()

    diffs = args.difficulties.split(",")
    rng = np.random.default_rng(args.seed)
    for k, d in enumerate(diffs):
        out_dir = Path(args.output_root) / f"colab_{args.tag}_{d}"
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"{out_dir} ya existe y no esta vacio; usa otro --tag")
        print(f"grabando {d} -> {out_dir}", flush=True)
        m = record(d, args.steps // len(diffs), args.n_envs, out_dir, rng,
                   args.min_steps, rand_seed=args.seed * 1000 + k, policy_name=args.policy)
        s = m["summary"]
        print(f"listo {d}: {s['episodes']} episodios, {s['total_steps']} steps, "
              f"win_rate={100*s['win_rate']:.1f}%, avg_len={s['avg_episode_length']:.0f}")


if __name__ == "__main__":
    main()
