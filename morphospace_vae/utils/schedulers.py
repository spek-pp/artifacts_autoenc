from __future__ import annotations

from dataclasses import dataclass


def _lerp(start: float, end: float, t: float) -> float:
    t = max(0.0, min(1.0, t))
    return start + (end - start) * t


@dataclass
class KLBetaScheduler:
    """KL annealing schedule supporting monotonic or cyclic beta ramps."""

    schedule_type: str = "monotonic"
    beta_start: float = 0.0
    beta_max: float = 1.0
    total_epochs: int = 200
    warmup_epochs: int = 50
    cycles: int = 4
    cycle_ramp_ratio: float = 0.5

    def beta(self, epoch: int) -> float:
        if self.beta_max <= self.beta_start:
            return self.beta_max

        if self.schedule_type == "monotonic":
            if self.warmup_epochs <= 1:
                return self.beta_max
            if epoch >= self.warmup_epochs:
                return self.beta_max
            progress = epoch / float(max(1, self.warmup_epochs - 1))
            return _lerp(self.beta_start, self.beta_max, progress)

        if self.schedule_type == "cyclic":
            cycles = max(1, self.cycles)
            total_epochs = max(1, self.total_epochs)
            cycle_length = max(1, total_epochs // cycles)

            phase_epoch = epoch % cycle_length
            ramp_length = max(1, int(round(cycle_length * self.cycle_ramp_ratio)))

            if phase_epoch >= ramp_length:
                return self.beta_max

            if ramp_length <= 1:
                return self.beta_max

            progress = phase_epoch / float(max(1, ramp_length - 1))
            return _lerp(self.beta_start, self.beta_max, progress)

        raise ValueError(f"Unknown schedule_type: {self.schedule_type}")
