"""Autoencoder con cuello de botella discreto (VQ-VAE, van den Oord et al. 2017):
64x64x3 -> embedding continuo 16x16x4 -> cuantizado a la entrada mas cercana de un
codice de K vectores -> 64x64x3. Codice actualizado por EMA (mas estable que solo
commitment loss).

Motivacion (ver arquitectura_actual.html, seccion 06): la cabeza de dinamica B1 (regresion continua, MSE)
promedia el futuro cuando hay incertidumbre (acciones raras, pocas muestras) -- eso
decodifica a una escena fuera de manifold. Con un codice discreto, la dinamica predice
una DISTRIBUCION categorica sobre el codice (cross-entropy) en vez de regresionar: puede
comprometerse a una entrada discreta en vez de promediar entradas distintas."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from autoencoder import Decoder, Encoder


class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_codes=512, embedding_dim=4, decay=0.99, eps=1e-5, commitment_cost=0.25):
        super().__init__()
        self.num_codes = num_codes
        self.embedding_dim = embedding_dim
        self.decay = decay
        self.eps = eps
        self.commitment_cost = commitment_cost

        embed = torch.randn(num_codes, embedding_dim) * 0.1
        self.register_buffer("embedding", embed)
        self.register_buffer("cluster_size", torch.zeros(num_codes))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, z):
        # z: (B, C, H, W) -> (B, H, W, C) para medir distancia por vector
        b, c, h, w = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, c)

        dist = (flat.pow(2).sum(1, keepdim=True)
                - 2 * flat @ self.embedding.t()
                + self.embedding.pow(2).sum(1))
        idx = dist.argmin(1)  # (B*H*W,)
        quantized = self.embedding[idx].view(b, h, w, c).permute(0, 3, 1, 2)

        if self.training:
            with torch.no_grad():
                flat_detached = flat.detach()
                onehot = F.one_hot(idx, self.num_codes).type(flat_detached.dtype)
                cluster_size = onehot.sum(0)
                embed_sum = onehot.t() @ flat_detached
                self.cluster_size.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                cluster_size_norm = (self.cluster_size + self.eps) / (n + self.num_codes * self.eps) * n
                self.embedding.copy_(self.embed_avg / cluster_size_norm.unsqueeze(1))

        commitment_loss = F.mse_loss(quantized.detach(), z) * self.commitment_cost
        quantized = z + (quantized - z).detach()  # straight-through
        idx = idx.view(b, h, w)
        return quantized, idx, commitment_loss


class AutoencoderVQ(nn.Module):
    def __init__(self, latent_channels=4, num_codes=512):
        super().__init__()
        self.encoder = Encoder(latent_channels)
        self.decoder = Decoder(latent_channels)
        self.vq = VectorQuantizerEMA(num_codes=num_codes, embedding_dim=latent_channels)

    def forward(self, x):
        z = self.encoder(x)
        zq, idx, commitment_loss = self.vq(z)
        return self.decoder(zq), zq, idx, commitment_loss

    def encode_to_indices(self, x):
        z = self.encoder(x)
        _, idx, _ = self.vq(z)
        return idx

    def indices_to_embedding(self, idx):
        """idx: (..., H, W) long -> (..., C, H, W) float, embeddings del codice."""
        emb = self.vq.embedding[idx]  # (..., H, W, C)
        return emb.movedim(-1, -3)
