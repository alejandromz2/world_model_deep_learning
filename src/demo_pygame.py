"""Demo interactiva: 16 frames reales de contexto -> rollout autorregresivo con la dinámica B1.

Controles: flechas = izquierda/derecha/arriba(salto)/abajo, R = reiniciar con un nuevo
episodio de contexto real, ESC = salir. Se muestra el fps medido en pantalla.
"""

from pathlib import Path

import numpy as np
import pygame
import torch

from autoencoder import Autoencoder
from dynamics import Dynamics
from latent_data import list_latent_files, split_latents_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
LATENT_DIR = ROOT / "data" / "latents"
CKPT_DIR = ROOT / "checkpoints"

SCALE = 8          # 64x64 -> 512x512 en pantalla
TARGET_FPS = 15
CONTEXT_LEN = 16   # frames reales con los que arranca cada rollout
INFER_SIGMA = 0.15  # sigma fijo bajo para modelos entrenados con ruido de contexto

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

    def __init__(self, device, ckpt_path=CKPT_DIR / "dyn_b1_rollout_ft_latest.pt"):
        self.device = device

        ae = Autoencoder(latent_channels=4).to(device)
        ae.load_state_dict(torch.load(CKPT_DIR / "ae_latest.pt", map_location=device, weights_only=False))
        ae.eval()
        self.encoder, self.decoder = ae.encoder, ae.decoder

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.window = ckpt["window"]
        self.mean = torch.tensor(ckpt["mean"], device=device).view(1, 1, 4, 1, 1)
        self.std = torch.tensor(ckpt["std"], device=device).view(1, 1, 4, 1, 1)
        self.sigma = torch.tensor([INFER_SIGMA if ckpt.get("context_noise") else 0.0], device=device)
        self.model = Dynamics(
            window=self.window, d_model=ckpt.get("d_model", 512),
            n_layers=ckpt.get("n_layers", 4), n_heads=ckpt.get("n_heads", 8),
        ).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.test_episodes = self._load_test_episodes()
        self.reset()

    def _load_test_episodes(self):
        files = list_latent_files(LATENT_DIR)
        splits = split_latents_by_level_seed(files)
        return [e for e in splits["test"] if len(e["actions"]) >= CONTEXT_LEN]

    @torch.no_grad()
    def reset(self):
        ep = self.test_episodes[np.random.randint(len(self.test_episodes))]
        z_real = torch.from_numpy(ep["z"][:CONTEXT_LEN].astype(np.float32)).to(self.device)
        a_real = torch.from_numpy(ep["actions"][:CONTEXT_LEN].astype(np.int64)).to(self.device)
        z_norm = (z_real.unsqueeze(0) - self.mean[:, 0]) / self.std[:, 0]
        self.z_ctx = z_norm  # (1, L, 4, 16, 16) normalizado
        self.a_ctx = a_real.unsqueeze(0)  # (1, L)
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
        z_in = self.z_ctx[:, -(self.window + 1):]
        a_in = self.a_ctx[:, -(self.window + 1):]
        z_hat = self.model(z_in, a_in, sigma=self.sigma)[:, -1]  # predicción del nuevo frame

        self.z_ctx = torch.cat([self.z_ctx, z_hat.unsqueeze(1)], dim=1)[:, -(self.window + 1):]
        placeholder = torch.zeros_like(self.a_ctx[:, :1])
        self.a_ctx = torch.cat([self.a_ctx, placeholder], dim=1)[:, -(self.window + 1):]
        self.last_frame = self._decode(z_hat)
        return self.last_frame


def main():
    device = get_device()
    print(f"device: {device}")
    world = World(device)

    pygame.init()
    screen = pygame.display.set_mode((64 * SCALE, 64 * SCALE + 40))
    pygame.display.set_caption("World Model CoinRun - demo B1")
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

        keys = pygame.key.get_pressed()
        action = action_from_keys(keys)
        frame = world.step(action)

        surf = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        surf = pygame.transform.scale(surf, (64 * SCALE, 64 * SCALE))
        screen.blit(surf, (0, 0))

        fps = clock.get_fps()
        hud = font.render(
            f"fps {fps:5.1f}  accion {ACTION_NAMES[action]:10s}  R=reset  ESC=salir", True, (255, 255, 255)
        )
        pygame.draw.rect(screen, (0, 0, 0), (0, 64 * SCALE, 64 * SCALE, 40))
        screen.blit(hud, (8, 64 * SCALE + 10))

        pygame.display.flip()
        clock.tick(TARGET_FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
