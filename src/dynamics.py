"""Dinámica latente (etapa 2): tokenizer + transformer causal + cabeza B1 determinista.

Token por frame: conv(z_t) -> vector d_model, + embedding(a_t) + embedding posicional
+ embedding del nivel de ruido de contexto sigma. Transformer causal con ventana
`window` produce h_t. La cabeza B1 predice z_{t+1} como residuo sobre z_t (regresión
directa, pérdida MSE) -- ver sección 3/B1 de propuesta_world_model_coinrun.html.

El ruido de contexto (sigma) es la mitigación de exposure bias de la sección 2.03:
el llamador decide si pasa z limpio (sigma=0) o z + sigma*ruido (entrenamiento con
ruido, sigma~U[0,0.7]); el modelo siempre recibe sigma como condicionamiento.
"""

import torch
import torch.nn as nn

N_ACTIONS = 15


class FrameTokenizer(nn.Module):
    """z_t (C,16,16) -> token (d_model,)."""

    def __init__(self, latent_channels=4, d_model=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_channels, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),   # 16 -> 8
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 8 -> 4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, d_model),
        )

    def forward(self, z):
        return self.net(z)


class B1Head(nn.Module):
    """h_t (d_model,) + z_t (C,16,16) -> z_hat_{t+1} (C,16,16), residual sobre z_t."""

    def __init__(self, latent_channels=4, d_model=512):
        super().__init__()
        self.proj = nn.Linear(d_model, 128 * 4 * 4)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 4 -> 8
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 8 -> 16
        )
        self.merge = nn.Sequential(
            nn.Conv2d(128 + latent_channels, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, latent_channels, 3, padding=1),
        )

    def forward(self, h, z_t):
        b = h.shape[0]
        hmap = self.proj(h).view(b, 128, 4, 4)
        hmap = self.up(hmap)  # (b, 128, 16, 16)
        x = torch.cat([hmap, z_t], dim=1)
        delta = self.merge(x)
        return z_t + delta


class Dynamics(nn.Module):
    def __init__(self, latent_channels=4, d_model=512, n_layers=4, n_heads=8, window=16):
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
        self.head = B1Head(latent_channels, d_model)

    def forward(self, z, actions, sigma=None, key_padding_mask=None):
        """z: (B, L, C, 16, 16) -- ya con el ruido que el llamador quiera aplicar.
        actions: (B, L) long. sigma: (B,) float, nivel de ruido de contexto usado para
        generar z (0 si z es limpio). Devuelve z_hat (B, L, C, 16, 16), donde z_hat[:, t]
        es la predicción de z_{t+1} a partir de z_{<=t} y a_{<=t}."""
        b, l = actions.shape
        if sigma is None:
            sigma = torch.zeros(b, device=z.device)

        tok = self.tokenizer(z.reshape(b * l, *z.shape[2:])).view(b, l, -1)
        sigma_tok = self.sigma_mlp(sigma.view(b, 1, 1))  # (B, 1, d_model), broadcast en L
        tok = tok + self.action_emb(actions) + self.pos_emb[:, :l] + sigma_tok

        causal_mask = torch.triu(torch.ones(l, l, device=z.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(tok, mask=causal_mask, src_key_padding_mask=key_padding_mask)

        z_hat = self.head(h.reshape(b * l, -1), z.reshape(b * l, *z.shape[2:]))
        return z_hat.view(b, l, *z.shape[2:])
