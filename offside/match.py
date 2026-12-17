"""Synthetic match situations with a known correct answer.

Every situation is a short moment around one pass. Because we create it, we
know the exact kick time and the exact position of every player, so we can
measure how wrong the camera system is.
"""

from dataclasses import dataclass

import numpy as np

from . import pitch

# Body points that count for offside. Arms and hands do not count, so they are
# not modelled. Offsets are (along running direction, sideways, height).
BODY_POINTS = {
    "head": (0.10, 0.00, 1.75),
    "shoulder_l": (0.05, 0.20, 1.45),
    "shoulder_r": (0.05, -0.20, 1.45),
    "hip_l": (0.00, 0.14, 0.95),
    "hip_r": (0.00, -0.14, 0.95),
    "knee_l": (0.12, 0.12, 0.50),
    "knee_r": (0.12, -0.12, 0.50),
    "foot_l": (0.05, 0.12, 0.08),
    "foot_r": (0.05, -0.12, 0.08),
}
BODY_NAMES = list(BODY_POINTS)
_OFFSETS = np.array(list(BODY_POINTS.values()))
_SWING = np.array([0, 0, 0, 0, 0, 0.18, -0.18, 0.35, -0.35])

STRIDE_HZ = 1.6
BALL_RADIUS = 0.11


@dataclass
class Situation:
    """One pass. Attackers come first in every player array."""

    seed: int
    kick_time: float
    duration: float
    start: np.ndarray  # (players, 2) ground position at t = 0
    velocity: np.ndarray  # (players, 2)
    phase: np.ndarray  # (players,) where in the stride each player starts
    n_attackers: int
    passer: int
    receiver: int
    ball_velocity: np.ndarray  # (3,) after the kick

    @property
    def n_players(self):
        return len(self.start)

    def players_at(self, t):
        """Body points of every player at time t: (players, body points, 3)."""
        ground = self.start + self.velocity * t
        speed = np.linalg.norm(self.velocity, axis=1)
        forward = self.velocity / np.maximum(speed, 1e-9)[:, None]
        side = np.stack([-forward[:, 1], forward[:, 0]], axis=1)
        swing = np.sin(2 * np.pi * STRIDE_HZ * t + self.phase) * np.minimum(speed / 6, 1)
        along = _OFFSETS[None, :, 0] + swing[:, None] * _SWING[None, :]

        points = np.empty((self.n_players, len(BODY_NAMES), 3))
        points[..., :2] = (
            ground[:, None, :]
            + along[..., None] * forward[:, None, :]
            + _OFFSETS[None, :, 1, None] * side[:, None, :]
        )
        points[..., 2] = _OFFSETS[None, :, 2]
        return points

    def _ball_at_feet(self, t):
        ground = self.start[self.passer] + self.velocity[self.passer] * t
        return np.array([ground[0] + 0.45, ground[1], BALL_RADIUS])

    def ball_at(self, t):
        """Ball centre at time t. It leaves the passer at kick_time."""
        if t <= self.kick_time:
            return self._ball_at_feet(t)
        return self._ball_at_feet(self.kick_time) + self.ball_velocity * (t - self.kick_time)


def make_situation(seed, margin=None, duration=0.8):
    """Create a random situation.

    margin is the true offside margin of the receiver in metres at the kick:
    positive means offside. If it is not given, a tight one is drawn at random.
    """
    from .decide import offside_margin

    rng = np.random.default_rng(seed)
    if margin is None:
        margin = rng.uniform(-0.6, 0.6)
    kick_time = rng.uniform(0.35, 0.45) * duration

    line = rng.uniform(78.0, 88.0)
    mid = pitch.WIDTH / 2

    # Attackers: goalkeeper, passer, receiver, then eight team-mates behind the line.
    attackers = [(12.0, mid), (line - rng.uniform(14, 24), rng.uniform(22, 46))]
    receiver_y = rng.uniform(18, 50)
    attackers.append((line, receiver_y))
    for y in rng.permutation(np.linspace(8, 60, 8)):
        attackers.append((line - rng.uniform(3, 30), y + rng.uniform(-2, 2)))

    # Defenders: goalkeeper, a back four, then six midfielders in front of them.
    defenders = [(pitch.LENGTH - rng.uniform(2, 7), mid + rng.uniform(-3, 3))]
    for y in (14, 28, 40, 54):
        defenders.append((line - abs(rng.normal(0, 0.5)), y + rng.uniform(-2, 2)))
    for y in np.linspace(10, 58, 6):
        defenders.append((line - rng.uniform(6, 22), y + rng.uniform(-2, 2)))

    start = np.array(attackers + defenders)
    n_attackers = len(attackers)
    passer, receiver = 1, 2

    velocity = rng.normal(0, 1.2, size=start.shape)
    velocity[:n_attackers, 0] += 2.5
    velocity[n_attackers:, 0] += rng.uniform(-3, 1)
    velocity[passer] = (rng.uniform(2, 4), rng.uniform(-0.5, 0.5))
    velocity[receiver] = (rng.uniform(5, 8), rng.uniform(-1, 1))
    velocity[0] = velocity[n_attackers] = (0.6, 0.1)

    situation = Situation(
        seed=seed,
        kick_time=kick_time,
        duration=duration,
        start=start,
        velocity=velocity,
        phase=rng.uniform(0, 2 * np.pi, len(start)),
        n_attackers=n_attackers,
        passer=passer,
        receiver=receiver,
        ball_velocity=np.zeros(3),
    )

    # Slide the receiver so the true margin at the kick is exactly what we want.
    current = offside_margin(
        situation.players_at(kick_time), situation.ball_at(kick_time), n_attackers, receiver
    )
    start[receiver, 0] += margin - current

    # Play the ball into the space in front of the receiver.
    ball = situation.ball_at(kick_time)
    speed = rng.uniform(14, 24)
    runner = start[receiver] + velocity[receiver] * kick_time
    flight = np.linalg.norm(runner - ball[:2]) / speed
    direction = runner + velocity[receiver] * flight - ball[:2]
    direction /= np.linalg.norm(direction)
    situation.ball_velocity = np.array([*(direction * speed), rng.uniform(0, 1.5)])
    return situation
