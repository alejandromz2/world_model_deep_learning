"""Dinamica latente, variante diffusion: mismo tronco (tokenizer + transformer causal)
que dynamics.py, pero la cabeza B1 (regresion determinista, MSE) se reemplaza por una
cabeza de denoising condicionada (DDIM, eps-prediction, schedule coseno).

Motivacion (ver conversacion/propuesta): el head determinista promedia el futuro cuando
hay incertidumbre -- eso es justo lo que se observo al saltar: pocas muestras de esa
accion en los datos, futuro ambiguo, y la regresion a MSE produce un z fuera de manifold
que decodifica a una escena distinta. Un head de diffusion puede "limpiar" iterativamente
un z ruidoso hacia el manifold real en vez de comprometerse de una vez a una unica
prediccion.

Diseño pensado para que la inferencia siga siendo viable en tiempo real: el tronco
(transformer, caro) se corre UNA vez por frame; el loop de denoising solo re-ejecuta el
head (liviano, conv) unos pocos pasos (n_steps, tipicamente 4-8).
"""
import math

import torch
import torch.nn as nn

from dynamics import N_ACTIONS, FrameTokenizer


class DiffusionHead(nn.Module):
    """h_t (d_model,) + nivel de ruido t + z_t (current, limpio o con contexto-noise) +
    z_noisy (candidato ruidoso del target z_{t+1}) -> eps_hat (C,16,16)."""

    def __init__(self, latent_channels=4, d_model=512):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.proj = nn.Linear(d_model, 128 * 4 * 4)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 4 -> 8
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 8 -> 16
        )
        self.merge = nn.Sequential(
            nn.Conv2d(128 + 2 * latent_channels, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, latent_channels, 3, padding=1),
        )

    def forward(self, h, z_t, z_noisy, t):
        b = h.shape[0]
        h = h + self.t_mlp(t.view(b, 1))
        hmap = self.proj(h).view(b, 128, 4, 4)
        hmap = self.up(hmap)  # (b, 128, 16, 16)
        x = torch.cat([hmap, z_t, z_noisy], dim=1)
        return self.merge(x)


class FiLMBlock(nn.Module):
    """Bloque conv residual modulado multiplicativamente por `cond` (FiLM: Perez et al.
    2018). A diferencia de concatenar la condicion como un canal mas (DiffusionHead), aqui
    la condicion controla directamente la escala/desplazamiento de CADA feature map, lo que
    le da al condicionamiento (accion + contexto) control fuerte sobre toda la computacion
    en vez de competir como una señal debil frente al atajo de identidad hacia z_t."""

    def __init__(self, channels, d_model):
        super().__init__()
        self.to_film = nn.Linear(d_model, 2 * channels)
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.GroupNorm(16, channels)
        self.act = nn.SiLU()

    def forward(self, x, cond):
        b, c = x.shape[0], x.shape[1]
        gamma, beta = self.to_film(cond).chunk(2, dim=-1)
        h = self.norm(self.conv(x))
        h = h * (1 + gamma.view(b, c, 1, 1)) + beta.view(b, c, 1, 1)
        return x + self.act(h)


class DiffusionHeadFiLM(nn.Module):
    """Misma interfaz que DiffusionHead (h, z_t, z_noisy, t) -> eps_hat, pero inyecta la
    condicion (h + nivel de ruido) via FiLM en cada bloque, a resolucion 16x16 completa,
    en vez de concatenar un mapa espacial derivado de h junto a z_t/z_noisy."""

    def __init__(self, latent_channels=4, d_model=512, width=128, n_blocks=4):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.in_conv = nn.Conv2d(2 * latent_channels, width, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMBlock(width, d_model) for _ in range(n_blocks)])
        self.out_conv = nn.Conv2d(width, latent_channels, 3, padding=1)

    def forward(self, h, z_t, z_noisy, t):
        cond = h + self.t_mlp(t.view(-1, 1))
        x = self.in_conv(torch.cat([z_t, z_noisy], dim=1))
        for blk in self.blocks:
            x = blk(x, cond)
        return self.out_conv(x)


class DiffusionDynamics(nn.Module):
    """Mismo tronco que Dynamics (dynamics.py); `encode` devuelve h por posicion en vez
    de aplicar una cabeza determinista."""

    def __init__(self, latent_channels=4, d_model=512, n_layers=4, n_heads=8, window=16, head="concat"):
        super().__init__()
        self.window = window
        self.latent_channels = latent_channels
        self.tokenizer = FrameTokenizer(latent_channels, d_model)
        self.action_emb = nn.Embedding(N_ACTIONS, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, window + 1, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.sigma_mlp = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.head = DiffusionHeadFiLM(latent_channels, d_model) if head == "film" else DiffusionHead(
            latent_channels, d_model)

    def encode(self, z, actions, sigma=None, key_padding_mask=None):
        """z: (B, L, C, 16, 16) -- el input ya con el ruido de CONTEXTO que el llamador
        quiera aplicar (igual que Dynamics.forward). Devuelve h (B, L, d_model), donde
        h[:, i] predice (via la cabeza) z_{i+1} a partir de z_{<=i}, a_{<=i}."""
        b, l = actions.shape
        if sigma is None:
            sigma = torch.zeros(b, device=z.device)

        tok = self.tokenizer(z.reshape(b * l, *z.shape[2:])).view(b, l, -1)
        sigma_tok = self.sigma_mlp(sigma.view(b, 1, 1))
        tok = tok + self.action_emb(actions) + self.pos_emb[:, :l] + sigma_tok

        causal_mask = torch.triu(torch.ones(l, l, device=z.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(tok, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        return h

    def predict_eps(self, h, z_t, z_noisy, t):
        """h, z_t, z_noisy: (B, L, ...) alineados por posicion; t: (B, L) nivel de ruido
        en [0, 1] por posicion. Devuelve eps_hat (B, L, C, 16, 16)."""
        b, l = h.shape[0], h.shape[1]
        eps_hat = self.head(
            h.reshape(b * l, -1),
            z_t.reshape(b * l, *z_t.shape[2:]),
            z_noisy.reshape(b * l, *z_noisy.shape[2:]),
            t.reshape(b * l),
        )
        return eps_hat.view(b, l, *z_t.shape[2:])


def alpha_bar(t, s=0.008):
    """Schedule coseno (Nichol & Dhariwal 2021), t en [0, 1]. alpha_bar(0) ~= 1 (sin ruido),
    alpha_bar(1) ~= 0 (ruido puro)."""
    return torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2


@torch.no_grad()
def sample_next_frame(model, z_ctx, a_ctx, device, sigma=None, n_steps=8):
    """DDIM deterministico (eta=0), eps-prediction. El tronco (transformer) se corre UNA
    sola vez; solo el head se re-evalua por paso de denoising.

    z_ctx, a_ctx: (B, L, ...) contexto (igual convencion que Dynamics/World.step: la
    ultima posicion de a_ctx es la accion que lleva al frame a predecir).
    Devuelve z_hat (B, C, 16, 16) -- la prediccion del frame siguiente."""
    b = z_ctx.shape[0]
    h = model.encode(z_ctx, a_ctx, sigma=sigma)
    h_last = h[:, -1]
    z_t_last = z_ctx[:, -1]

    z_noisy = torch.randn_like(z_t_last)
    ts = torch.linspace(1.0, 0.0, n_steps + 1, device=z_ctx.device)
    z0_pred = z_noisy
    for i in range(n_steps):
        t_cur = ts[i].expand(b)
        t_next = ts[i + 1].expand(b)
        ab_cur = alpha_bar(t_cur).view(b, 1, 1, 1).clamp(min=1e-5)
        ab_next = alpha_bar(t_next).view(b, 1, 1, 1)

        eps_hat = model.head(h_last, z_t_last, z_noisy, t_cur)
        z0_pred = (z_noisy - torch.sqrt(1 - ab_cur) * eps_hat) / torch.sqrt(ab_cur)
        z_noisy = torch.sqrt(ab_next) * z0_pred + torch.sqrt(1 - ab_next) * eps_hat

    return z0_pred
