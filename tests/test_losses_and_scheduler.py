import torch

from morphospace_vae.losses import chamfer_distance
from morphospace_vae.utils.schedulers import KLBetaScheduler


def test_chamfer_zero_for_identical_sets() -> None:
    x = torch.randn(2, 64, 3)
    loss = chamfer_distance(x, x, chunk_size=32)
    assert loss.item() < 1e-6


def test_monotonic_kl_scheduler_reaches_max() -> None:
    sched = KLBetaScheduler(schedule_type="monotonic", beta_start=0.0, beta_max=1.0, warmup_epochs=5)
    vals = [sched.beta(e) for e in range(8)]
    assert vals[0] == 0.0
    assert vals[4] == 1.0
    assert vals[-1] == 1.0
    assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))


def test_cyclic_kl_scheduler_cycles() -> None:
    sched = KLBetaScheduler(
        schedule_type="cyclic",
        beta_start=0.0,
        beta_max=1.0,
        total_epochs=12,
        cycles=3,
        cycle_ramp_ratio=0.5,
    )
    vals = [sched.beta(e) for e in range(12)]
    # epoch 0: start of cycle
    assert vals[0] == 0.0
    # epoch 4: start of next cycle (since cycle_length=4)
    assert vals[4] == 0.0
    assert max(vals) == 1.0
