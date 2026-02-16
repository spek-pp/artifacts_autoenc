import torch

from morphospace_vae.models import PointNetFoldingVAE


def test_vae_forward_shapes() -> None:
    model = PointNetFoldingVAE(latent_dim=16, num_points=128)
    x = torch.randn(4, 128, 3)

    recon, mu, logvar, z = model(x)

    assert recon.shape == (4, 128, 3)
    assert mu.shape == (4, 16)
    assert logvar.shape == (4, 16)
    assert z.shape == (4, 16)
