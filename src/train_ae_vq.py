"""Entrena el autoencoder VQ-VAE (etapa 1, variante discreta)."""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from autoencoder_vq import AutoencoderVQ
from data import FrameDataset, list_episode_files, split_by_level_seed

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
SAMPLES_DIR = ROOT / "samples"
CKPT_DIR.mkdir(exist_ok=True)
SAMPLES_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main(epochs=10, batch_size=64, lr=2e-4, num_codes=512, ckpt_every_steps=200):
    device = get_device()
    print(f"device: {device}  num_codes: {num_codes}")

    files = list_episode_files(ROOT / "data" / "raw")
    splits, _ = split_by_level_seed(files)
    train_ds = FrameDataset(splits["train"])
    val_ds = FrameDataset(splits["val"])
    print(f"frames train: {len(train_ds)}  val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = AutoencoderVQ(latent_channels=4, num_codes=num_codes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    step = 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for x in train_loader:
            x = x.to(device)
            x_hat, zq, idx, commitment_loss = model(x)
            recon_loss = torch.nn.functional.l1_loss(x_hat, x)
            loss = recon_loss + commitment_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            step += 1
            if step % 20 == 0:
                dt = time.time() - t0
                n_used = idx.unique().numel()
                print(f"epoch {epoch} step {step}  recon {recon_loss.item():.4f}  "
                      f"commit {commitment_loss.item():.5f}  codes_usados(batch) {n_used}/{num_codes}  "
                      f"({step * batch_size / dt:.1f} frames/s)")

            if step % ckpt_every_steps == 0:
                torch.save(model.state_dict(), CKPT_DIR / "ae_vq_latest.pt")

        model.eval()
        with torch.no_grad():
            val_losses = []
            sample_batch = None
            for x in val_loader:
                x = x.to(device)
                x_hat, zq, idx, commitment_loss = model(x)
                val_losses.append(torch.nn.functional.l1_loss(x_hat, x).item())
                if sample_batch is None:
                    sample_batch = (x[:8].cpu(), x_hat[:8].cpu())
            val_loss = sum(val_losses) / max(1, len(val_losses))
            print(f"== epoch {epoch} val_loss {val_loss:.4f} ==")

            if sample_batch is not None:
                x, x_hat = sample_batch
                grid = torch.cat([x, x_hat], dim=0)
                save_image(grid, SAMPLES_DIR / f"ae_vq_epoch{epoch:02d}.png", nrow=8)

        torch.save(model.state_dict(), CKPT_DIR / "ae_vq_latest.pt")

    print(f"listo. checkpoint final en {CKPT_DIR / 'ae_vq_latest.pt'}")


if __name__ == "__main__":
    main()
