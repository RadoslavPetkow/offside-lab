"""Measuring the system on many situations with known answers."""

from dataclasses import dataclass

import numpy as np

from .camera import stadium_cameras
from .decide import is_offside
from .match import make_situation
from .observe import FPS, PIXEL_NOISE, record
from .pipeline import decide

CLEAR_MARGIN = 0.10


@dataclass
class Report:
    n: int
    mean_error_cm: float
    worst_error_cm: float
    mean_kick_error_ms: float
    correct: float
    correct_clear: float
    correct_tight: float

    def __str__(self):
        limit = round(CLEAR_MARGIN * 100)
        return "\n".join([
            f"situations                 {self.n}",
            f"mean margin error          {self.mean_error_cm:.1f} cm",
            f"worst margin error         {self.worst_error_cm:.1f} cm",
            f"mean kick time error       {self.mean_kick_error_ms:.1f} ms",
            f"correct decisions          {self.correct:.1%}",
            f"  margin over {limit} cm        {self.correct_clear:.1%}",
            f"  margin under {limit} cm       {self.correct_tight:.1%}",
        ])


def evaluate(n=1000, fps=FPS, noise=PIXEL_NOISE, known_kick=False, first_seed=0):
    cameras = stadium_cameras()
    true, measured, kick_errors = [], [], []
    for seed in range(first_seed, first_seed + n):
        margin = float(np.random.default_rng(seed + 7_000_003).uniform(-0.6, 0.6))
        situation = make_situation(seed, margin=margin)
        recording = record(situation, cameras, fps=fps, noise=noise)
        result = decide(
            recording,
            cameras,
            situation.n_attackers,
            situation.receiver,
            known_kick_time=situation.kick_time if known_kick else None,
        )
        true.append(margin)
        measured.append(result.margin)
        kick_errors.append(abs(result.kick_time - situation.kick_time))

    true, measured = np.array(true), np.array(measured)
    errors = np.abs(measured - true)
    right = is_offside(measured) == is_offside(true)
    clear = np.abs(true) > CLEAR_MARGIN
    return Report(
        n=n,
        mean_error_cm=float(errors.mean() * 100),
        worst_error_cm=float(errors.max() * 100),
        mean_kick_error_ms=float(np.mean(kick_errors) * 1000),
        correct=float(right.mean()),
        correct_clear=float(right[clear].mean()) if clear.any() else float("nan"),
        correct_tight=float(right[~clear].mean()) if (~clear).any() else float("nan"),
    )
