"""Demo interactiva: 16 frames reales de contexto -> rollout autorregresivo con la dinámica B1.

Controles: flechas = izquierda/derecha/arriba(salto)/abajo, R = reiniciar con un nuevo
episodio de contexto real, ESC = salir (con varios --tags: 1-9 cambia de modelo).

Uso:
    python src/demo_pygame.py                                  # modelo por defecto (DEFAULT_TAGS)
    python src/demo_pygame.py --tags b1_v2_rollout_ft_plain b1_colab_rollout_ft_plain  # comparar
"""

import argparse
from pathlib import Path

import numpy as np
import pygame
import torch

from autoencoder import Autoencoder
from dynamics import Dynamics
from data import BASE_DIRS
from latent_data import list_latent_files, split_latents_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"

# modelo de la demo: datos humanos + espejo + scripted v1 y v2 (quietud y choques largos)
# + fine-tune encadenado. Con --tags se pueden cargar otros (teclas 1..N).
DEFAULT_TAGS = ["b1_v2_rollout_ft_plain"]

SCALE = 8          # 64x64 -> 512x512 en pantalla
TARGET_FPS = 15
CONTEXT_LEN = 32   # frames reales con los que arranca cada rollout (= window del modelo,
# subido de 16 a 32 junto con la dinamica para que el contexto inicial aproveche toda
# la memoria del modelo desde el primer frame)
INFER_SIGMA = 0.08  # ruido de contexto REAL inyectado en cada paso (ver step()) y nivel
# que se le dice al modelo que asuma (consistente con como se entrenamos: sigma de
# condicionamiento = sigma real del ruido). Mas bajo que el sigma de entrenamiento
# (0.15) -- un sigma mas chico ya alcanza para romper la convergencia a punto fijo
# (ver conversacion) con menos riesgo de inducir blur por "incertidumbre" artificial.

# clamp adaptativo del paso latente (mitigacion de exposure bias en INFERENCIA, sin
# reentrenar nada): acota ||z_hat - z_t|| a K_FACTOR veces el promedio movil de los pasos
# recientes "normales". Validado con test de discontinuidad controlado (K=32 pasos
# sostenidos de salto/izquierda: ratio de cambio de escena vs seguir derecho baja de
# 6.7x/4.4x a ~1.4x/1.3x) Y con test de divergencia entre acciones (confirma que la
# respuesta real a los controles NO se pierde con el clamp).
CLAMP_K_FACTOR = 0.8
CLAMP_EMA_BETA = 0.9
CLAMP_INIT_SCALE = 10.0
# piso del EMA: sin esto, el EMA se autoalimenta hacia 0 con el tiempo (cada paso
# clampeado reduce la referencia del proximo clamp, en espiral) incluso cuando el
# modelo ya dejo de colapsar genuinamente (gracias a la inyeccion de ruido de abajo)
# -- confirmado midiendo raw_norm estable (~1.3-1.4) mientras el EMA seguia cayendo a
# ~0 y ahogaba esa señal sana. El piso evita que el propio mecanismo de seguridad
# termine asfixiando el movimiento normal tras caminar un rato.
CLAMP_EMA_FLOOR = 1.5

# red de seguridad: si una accion nunca vista sostenida muchos pasos (p. ej. salto
# mantenido 15+ frames -- un humano tapea el salto, no lo mantiene asi en los datos de
# entrenamiento) deriva hacia una region del latente que decodifica a pantalla negra/plana,
# congela el frame en vez de mostrar el colapso. El clamp de arriba solo limita la
# MAGNITUD del paso -- no evita una deriva sostenida en una direccion fija, asi que esto
# es necesario como ultima barrera visible en la demo.
COLLAPSE_STD_THRESH = 0.02

# limite duro en el espacio latente normalizado: los datos reales de entrenamiento caen
# en [-5.9, 5.9] aprox. (medido sobre el train set). Cualquier prediccion fuera de un
# margen generoso es, con certeza, una excursion fuera de distribucion -- el decoder
# produce ruido tipo "tablero de ajedrez" en vez de una escena, un modo de falla DISTINTO
# al colapso a negro (alta varianza de pixel, no baja) que el chequeo de arriba no detecta.
HARD_Z_CLIP = 8.0

# limitacion real del modelo (B1 determinista), no un bug de inferencia: en rollouts
# autorregresivos muy largos con la MISMA accion sostenida (150+ pasos, ~10-15s de juego),
# converge a un punto fijo y deja de cambiar -- confirmado midiendo el delta SIN clamp,
# que tambien cae a ~0 por cuenta propia. No se encontro una mitigacion de entrenamiento
# efectiva a tiempo (ver conversacion). Mitigacion de inferencia: si el cambio real se
# mantiene degenerado muchos frames seguidos, reiniciar el contexto con un aviso visible
# en vez de dejar la demo mostrando una imagen fija indefinidamente.
STAGNATION_NORM_THRESH = 0.05
STAGNATION_FRAMES_LIMIT = 45  # ~3s a 15fps

# combos de data.py / data.action_histogram, en el mismo orden que las acciones del dataset
ACTION_NAMES = [
    "LEFT+DOWN", "LEFT", "LEFT+UP", "DOWN", "NOOP", "UP",
    "RIGHT+DOWN", "RIGHT", "RIGHT+UP", "D", "A", "W", "S", "Q", "E",
]
NOOP = ACTION_NAMES.index("NOOP")


def action_from_keys(keys):
    left = keys[pygame.K_LEFT]
    right = keys[pygame.K_RIGHT]
    up = keys[pygame.K_UP]
    down = keys[pygame.K_DOWN]
    if left and up:
        return ACTION_NAMES.index("LEFT+UP")
    if right and up:
        return ACTION_NAMES.index("RIGHT+UP")
    if left and down:
        return ACTION_NAMES.index("LEFT+DOWN")
    if right and down:
        return ACTION_NAMES.index("RIGHT+DOWN")
    if left:
        return ACTION_NAMES.index("LEFT")
    if right:
        return ACTION_NAMES.index("RIGHT")
    if up:
        return ACTION_NAMES.index("UP")
    if down:
        return ACTION_NAMES.index("DOWN")
    return NOOP


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class World:
    """Mantiene el contexto latente (ventana deslizante) y produce frames vía el decoder."""

    def __init__(self, device, tags=None):
        # checkpoint final: igual receta ganadora (dataset ampliado 1416 episodios +
        # action-weighted sampler + perdida ponderada por accion + ruido de contexto
        # real alineado train/inferencia) pero con ventana de atencion ampliada de 16 a
        # 32 frames -- un detalle de escenario (p. ej. un escalon/profundidad) que ya
        # salio de la ventana de 16 frames se "olvidaba" y el modelo lo rellenaba con
        # piso plano generico (ver conversacion). Con 32 frames esa memoria dura el
        # doble. Validado: ratios 1.0-1.28x en K=4/16/32, estable en 96 pasos sostenidos.
        self.device = device

        ae = Autoencoder(latent_channels=4).to(device)
        ae.load_state_dict(torch.load(CKPT_DIR / "ae_latest.pt", map_location=device, weights_only=False))
        ae.eval()
        self.encoder, self.decoder = ae.encoder, ae.decoder

        self.models = []
        for tag in tags or DEFAULT_TAGS:
            path = CKPT_DIR / f"dyn_{tag}_latest.pt"
            if not path.exists():
                print(f"(se omite {tag}: no existe {path.name})")
                continue
            ckpt = torch.load(path, map_location=device, weights_only=False)
            model = Dynamics(
                window=ckpt["window"], d_model=ckpt.get("d_model", 512),
                n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8),
                n_anchor=ckpt.get("n_anchor", 0),
            ).to(device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            self.models.append({
                "tag": tag, "model": model, "window": ckpt["window"],
                "mean": torch.tensor(ckpt["mean"], device=device).view(1, 1, 4, 1, 1),
                "std": torch.tensor(ckpt["std"], device=device).view(1, 1, 4, 1, 1),
                "sigma": torch.tensor([INFER_SIGMA if ckpt.get("context_noise") else 0.0], device=device),
            })
            print(f"[{len(self.models)}] {tag}  (ventana {ckpt['window']})")
        assert self.models, "ningun checkpoint encontrado"

        self.test_episodes = self._load_test_episodes()
        self.select(0, reset=False)
        self.step_ema = CLAMP_INIT_SCALE
        self.last_clamped = False
        self.last_frozen = False
        self.last_raw_norm = 0.0
        self.reset()

    def select(self, i, reset=True):
        """Activa el modelo i. El contexto inicial usa tantos frames reales como la ventana
        del modelo (16 o 32), asi cada modelo arranca con la memoria que espera."""
        m = self.models[i]
        self.idx, self.tag, self.model = i, m["tag"], m["model"]
        self.window, self.mean, self.std, self.sigma = m["window"], m["mean"], m["std"], m["sigma"]
        self.ctx_len = min(CONTEXT_LEN, self.window)
        if reset:
            self.reset()

    def _load_test_episodes(self):
        files = list_latent_files(LATENT_DIR)
        splits = split_latents_by_level_seed(files)
        # solo test humano (+ espejo): los colab_* scripted no son escenas de juego humano
        return [e for e in splits["test"]
                if e["source_dir"] in BASE_DIRS and len(e["actions"]) >= CONTEXT_LEN]

    @torch.no_grad()
    def reset(self):
        ep = self.test_episodes[np.random.randint(len(self.test_episodes))]
        z_real = torch.from_numpy(ep["z"][:self.ctx_len].astype(np.float32)).to(self.device)
        a_real = torch.from_numpy(ep["actions"][:self.ctx_len].astype(np.int64)).to(self.device)
        z_norm = (z_real.unsqueeze(0) - self.mean[:, 0]) / self.std[:, 0]
        self.z_ctx = z_norm  # (1, L, 4, 16, 16) normalizado
        self.anchor = z_norm[:, -1].clone()  # ultimo frame real: ancla fija (modelos con n_anchor)
        self.a_ctx = a_real.unsqueeze(0)  # (1, L)
        self.step_ema = CLAMP_INIT_SCALE
        self.stagnant_frames = 0
        self.auto_reset_notice = 0
        self.last_frame = self._decode(self.z_ctx[:, -1])

    @torch.no_grad()
    def _decode(self, z_norm_last):
        z = z_norm_last * self.std[:, 0] + self.mean[:, 0]
        x = self.decoder(z)[0].clamp(0, 1).cpu().numpy()
        return (x.transpose(1, 2, 0) * 255).astype(np.uint8)

    @torch.no_grad()
    def step(self, action):
        # a_ctx[-1] es la acción que lleva del último frame de contexto al siguiente:
        # la sobreescribe la tecla que el usuario presiona ahora.
        self.a_ctx[:, -1] = action
        # ruido real de contexto (mismo nivel que el modelo aprendio a tolerar en
        # entrenamiento, ver context_noise en train_dynamics.py). Clave: rompe la
        # convergencia a un punto fijo exacto bajo accion sostenida -- un punto fijo
        # requiere que el input sea identico paso a paso, y el ruido fresco en cada
        # paso lo impide matematicamente. Se inyecta solo en el INPUT al modelo; el
        # contexto guardado (self.z_ctx) y lo que se decodifica siguen limpios.
        z_noisy_in = self.z_ctx + INFER_SIGMA * torch.randn_like(self.z_ctx)
        z_in = z_noisy_in[:, -(self.window + 1):]
        a_in = self.a_ctx[:, -(self.window + 1):]
        anc = {"anchor": self.anchor} if self.model.n_anchor else {}
        z_hat = self.model(z_in, a_in, sigma=self.sigma, **anc)[:, -1]  # predicción del nuevo frame
        z_hat = z_hat.clamp(-HARD_Z_CLIP, HARD_Z_CLIP)  # fuera de esto, garantizado fuera de distribucion

        z_before = self.z_ctx[:, -1]
        delta = z_hat - z_before
        norm = delta.norm()
        max_norm = CLAMP_K_FACTOR * self.step_ema
        self.last_clamped = norm.item() > max_norm
        self.last_raw_norm = norm.item()
        if self.last_clamped:
            delta = delta * (max_norm / norm.clamp(min=1e-6))
            z_hat = z_before + delta

        # NOTA: hubo aqui un freeze-por-colapso basado en std de pixel, sacado porque daba
        # falsos positivos en escenas legitimas con mucha area oscura uniforme (paredes) --
        # una vez congelado el contexto no avanzaba, auto-reforzando el freeze para siempre
        # ("no puedo avanzar, se queda pegado", reportado jugando). El HARD_Z_CLIP de
        # arriba ya cubre la explosion a ruido de forma mas fundamental, sin ese problema.
        decoded = self._decode(z_hat)
        self.last_frozen = False
        self.step_ema = max(
            CLAMP_EMA_BETA * self.step_ema + (1 - CLAMP_EMA_BETA) * delta.norm().item(),
            CLAMP_EMA_FLOOR,
        )

        self.z_ctx = torch.cat([self.z_ctx, z_hat.unsqueeze(1)], dim=1)[:, -(self.window + 1):]
        placeholder = torch.zeros_like(self.a_ctx[:, :1])
        self.a_ctx = torch.cat([self.a_ctx, placeholder], dim=1)[:, -(self.window + 1):]
        self.last_frame = decoded

        # el auto-reset se probo y se saco: reiniciar sin que el usuario lo pida se sentia
        # como un bug nuevo ("el juego se reinicia solo"), no como una mejora. Se deja el
        # contador visible (estancado=N/45 en el HUD) para que la persona decida presionar
        # R si lo nota -- recuperacion explicita, no magia automatica sorpresiva.
        if self.last_raw_norm < STAGNATION_NORM_THRESH:
            self.stagnant_frames += 1
        else:
            self.stagnant_frames = 0

        return self.last_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=None, help="checkpoints dyn_<tag>_latest.pt (teclas 1..N)")
    args = ap.parse_args()
    device = get_device()
    print(f"device: {device}")
    world = World(device, tags=args.tags)

    pygame.init()
    screen = pygame.display.set_mode((64 * SCALE, 64 * SCALE + 84))
    pygame.display.set_caption(f"World Model CoinRun - [{world.idx + 1}] {world.tag}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 18)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    world.reset()
                elif pygame.K_1 <= event.key <= pygame.K_9 and event.key - pygame.K_1 < len(world.models):
                    world.select(event.key - pygame.K_1)
                    pygame.display.set_caption(f"World Model CoinRun - [{world.idx + 1}] {world.tag}")

        keys = pygame.key.get_pressed()
        action = action_from_keys(keys)
        frame = world.step(action)

        surf = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        surf = pygame.transform.scale(surf, (64 * SCALE, 64 * SCALE))
        screen.blit(surf, (0, 0))

        fps = clock.get_fps()
        if pygame.key.get_focused():
            hud = font.render(
                f"fps {fps:5.1f}  accion {ACTION_NAMES[action]:10s}  R=reset  ESC=salir", True, (255, 255, 255)
            )
        else:
            hud = font.render(
                "SIN FOCO -- clic en esta ventana para que las flechas respondan", True, (255, 80, 80)
            )
        if world.stagnant_frames >= STAGNATION_FRAMES_LIMIT:
            debug = font.render(
                "escena estabilizada -- presiona R para reiniciar el contexto", True, (255, 120, 120),
            )
        else:
            debug = font.render(
                f"paso_norm={world.last_raw_norm:6.2f}  recortado={world.last_clamped}  "
                f"estancado={world.stagnant_frames:2d}/{STAGNATION_FRAMES_LIMIT}",
                True, (255, 220, 120) if world.last_clamped else (150, 150, 150),
            )
        n = len(world.models)
        model_line = font.render(f"[{world.idx + 1}/{n}] {world.tag}  (1-{n} cambia)" if n > 1 else world.tag,
                                 True, (120, 200, 255))
        pygame.draw.rect(screen, (0, 0, 0), (0, 64 * SCALE, 64 * SCALE, 84))
        screen.blit(model_line, (8, 64 * SCALE + 6))
        screen.blit(hud, (8, 64 * SCALE + 30))
        screen.blit(debug, (8, 64 * SCALE + 54))

        pygame.display.flip()
        clock.tick(TARGET_FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
