from __future__ import annotations

import math

import torch
from torch import nn


def _conv_block(in_channels: int, out_channels: int, use_bn: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm1d(out_channels))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _build_folding_seed(num_points: int) -> torch.Tensor:
    # Create a near-square 2D grid and trim to exact num_points.
    side_a = int(math.sqrt(num_points))
    side_b = int(math.ceil(num_points / max(1, side_a)))

    xs = torch.linspace(-1.0, 1.0, steps=side_a)
    ys = torch.linspace(-1.0, 1.0, steps=side_b)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)
    return grid[:num_points]


class PointNetEncoderNoTransform(nn.Module):
    """PointNet-style encoder without T-Net alignment."""

    def __init__(
        self,
        latent_dim: int,
        channels: tuple[int, ...] = (64, 128, 256, 512),
        use_bn: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError("channels must contain at least 2 entries")

        conv_layers: list[nn.Module] = []
        in_c = 3
        for out_c in channels:
            conv_layers.append(_conv_block(in_c, out_c, use_bn=use_bn))
            in_c = out_c
        self.shared_mlp = nn.Sequential(*conv_layers)

        final_c = channels[-1]
        self.global_mlp = nn.Sequential(
            nn.Linear(final_c, final_c),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(final_c, final_c // 2),
            nn.ReLU(inplace=True),
        )
        self.mu_head = nn.Linear(final_c // 2, latent_dim)
        self.logvar_head = nn.Linear(final_c // 2, latent_dim)

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            points: [B, N, 3]
        Returns:
            mu: [B, D]
            logvar: [B, D]
        """
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"Expected [B, N, 3], got {tuple(points.shape)}")

        x = points.transpose(1, 2).contiguous()  # [B, 3, N]
        x = self.shared_mlp(x)                   # [B, C, N]
        x = torch.max(x, dim=2).values           # [B, C]
        x = self.global_mlp(x)                   # [B, C/2]

        mu = self.mu_head(x)
        logvar = self.logvar_head(x)
        return mu, logvar


class PointWiseMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        cur = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU(inplace=True))
            cur = h
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FoldingNetDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        num_points: int = 2048,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_points = num_points

        seed = _build_folding_seed(num_points)
        self.register_buffer("seed", seed, persistent=False)

        self.fold1 = PointWiseMLP(in_dim=latent_dim + 2, hidden_dims=hidden_dims, out_dim=3)
        self.fold2 = PointWiseMLP(in_dim=latent_dim + 2 + 3, hidden_dims=hidden_dims, out_dim=3)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, D]
        Returns:
            reconstructed point cloud: [B, N, 3]
        """
        if z.ndim != 2:
            raise ValueError(f"Expected [B, D], got {tuple(z.shape)}")

        batch_size = z.shape[0]
        grid = self.seed.to(device=z.device, dtype=z.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        z_expand = z.unsqueeze(1).expand(-1, self.num_points, -1)

        fold1_in = torch.cat([grid, z_expand], dim=-1)
        coarse = self.fold1(fold1_in)

        fold2_in = torch.cat([coarse, grid, z_expand], dim=-1)
        fine = self.fold2(fold2_in)
        return fine


class PointNetFoldingVAE(nn.Module):
    """
    VAE with PointNet encoder (without T-Net) and FoldingNet-style decoder.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        num_points: int = 2048,
        encoder_channels: tuple[int, ...] = (64, 128, 256, 512),
        decoder_hidden_dims: tuple[int, ...] = (512, 512, 256),
        use_bn: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_points = num_points

        self.encoder = PointNetEncoderNoTransform(
            latent_dim=latent_dim,
            channels=encoder_channels,
            use_bn=use_bn,
            dropout=dropout,
        )
        self.decoder = FoldingNetDecoder(
            latent_dim=latent_dim,
            num_points=num_points,
            hidden_dims=decoder_hidden_dims,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(points)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(points)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z
