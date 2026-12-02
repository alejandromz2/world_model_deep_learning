"""Autoencoder convolucional: 64x64x3 -> latente 16x16x4 -> 64x64x3 (etapa 1)."""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),   # 64 -> 32
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 32 -> 16
            nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, latent_channels, 1),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_channels, 128, 1),
            nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(16, 128), nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 16 -> 32
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),     # 32 -> 64
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class Autoencoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.encoder = Encoder(latent_channels)
        self.decoder = Decoder(latent_channels)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z
