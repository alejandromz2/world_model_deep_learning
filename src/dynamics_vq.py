"""Dinamica latente sobre codice discreto (VQ-VAE): mismo tronco (tokenizer + transformer
causal) que dynamics.py, pero la cabeza B1 (regresion continua, MSE) se reemplaza por una
cabeza de CLASIFICACION: logits sobre las `num_codes` entradas del codice, por celda
espacial (16x16), entrenada con cross-entropy contra el indice real de z_{t+1}.

La entrada del tronco sigue siendo un tensor continuo (C,16,16) -- el embedding del
codice VQ ya elegido para cada celda, no el indice -- asi se reusa el FrameTokenizer tal
cual (una conv no necesita que la entrada sea "la original del AE", solo un tensor
continuo con esa forma)."""

import torch
import torch.nn as nn

from dynamics import N_ACTIONS, FrameTokenizer


class DiscreteHead(nn.Module):
    """h_t (d_model,) + z_t (embedding actual, C,16,16) -> logits (num_codes,16,16)."""

    def __init__(self, latent_channels=4, d_model=512, num_codes=512):
        super().__init__()
        self.proj = nn.Linear(d_model, 128 * 4 * 4)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 4 -> 8
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),  # 8 -> 16
        )
        self.merge = nn.Sequential(
            nn.Conv2d(128 + latent_channels, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, num_codes, 3, padding=1),
        )

    def forward(self, h, z_t):
        b = h.shape[0]
        hmap = self.proj(h).view(b, 128, 4, 4)
        hmap = self.up(hmap)
        x = torch.cat([hmap, z_t], dim=1)
        return self.merge(x)  # (b, num_codes, 16, 16)


class DynamicsVQ(nn.Module):
    def __init__(self, latent_channels=4, d_model=512, n_layers=4, n_heads=8, window=16, num_codes=512):
        super().__init__()
        self.window = window
        self.latent_channels = latent_channels
        self.num_codes = num_codes
        self.tokenizer = FrameTokenizer(latent_channels, d_model)
        self.action_emb = nn.Embedding(N_ACTIONS, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, window + 1, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.head = DiscreteHead(latent_channels, d_model, num_codes)

    def forward(self, z, actions, key_padding_mask=None):
        """z: (B, L, C, 16, 16) embeddings continuos del codice VQ (ya elegido). actions:
        (B, L) long. Devuelve logits (B, L, num_codes, 16, 16): logits[:, t] predice el
        indice de z_{t+1} a partir de z_{<=t}, a_{<=t}."""
        b, l = actions.shape
        tok = self.tokenizer(z.reshape(b * l, *z.shape[2:])).view(b, l, -1)
        tok = tok + self.action_emb(actions) + self.pos_emb[:, :l]

        causal_mask = torch.triu(torch.ones(l, l, device=z.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(tok, mask=causal_mask, src_key_padding_mask=key_padding_mask)

        logits = self.head(h.reshape(b * l, -1), z.reshape(b * l, *z.shape[2:]))
        return logits.view(b, l, self.num_codes, *z.shape[-2:])
