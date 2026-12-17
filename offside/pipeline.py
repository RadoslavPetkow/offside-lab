"""From camera pixels to an offside decision."""

from dataclasses import dataclass

import numpy as np

from .decide import is_offside, offside_line, offside_margin
from .triangulate import triangulate

# A dribbled ball moves at a few m/s, a pass at 14 m/s or more.
KICK_SPEED = 9.0
# A single fast step can be pixel noise, so the ball has to stay fast.
STEPS_IN_A_ROW = 3


@dataclass
class Decision:
    offside: bool
    margin: float
    line: float
    kick_frame: int
    kick_time: float
    players: np.ndarray
    ball: np.ndarray


def find_kick_frame(ball, times, threshold=KICK_SPEED):
    """Last frame before the ball speeds up and stays fast.

    This is the simple version: it can only answer with a whole frame, so it is
    wrong by up to 1/fps seconds, and sometimes by one frame more.
    """
    speed = np.linalg.norm(np.diff(ball, axis=0), axis=1) / np.diff(times)
    fast = speed > threshold
    for i in range(len(fast) - STEPS_IN_A_ROW + 1):
        if fast[i : i + STEPS_IN_A_ROW].all():
            return i
    raise ValueError("no kick found: the ball never moves fast enough")


def _positions_at(recording, cameras, t):
    """Players and ball at any time, on a straight line between two frames."""
    after = int(np.clip(np.searchsorted(recording.times, t), 1, len(recording.times) - 1))
    pair = slice(after - 1, after + 1)
    players = triangulate(recording.players[:, pair], recording.players_seen[:, pair], cameras)
    ball = triangulate(recording.ball[:, pair], recording.ball_seen[:, pair], cameras)
    t0, t1 = recording.times[pair]
    weight = (t - t0) / (t1 - t0)
    return players[0] * (1 - weight) + players[1] * weight, ball[0] * (1 - weight) + ball[1] * weight


def decide(recording, cameras, n_attackers, receiver, known_kick_time=None):
    """Decide whether the receiver is offside.

    known_kick_time skips the kick detection. It exists only to measure how much
    of the error comes from the kick and how much from the positions.
    """
    if known_kick_time is None:
        ball_path = triangulate(recording.ball, recording.ball_seen, cameras)
        kick_frame = find_kick_frame(ball_path, recording.times)
        kick_time = float(recording.times[kick_frame])
        ball = ball_path[kick_frame]
        players = triangulate(
            recording.players[:, kick_frame], recording.players_seen[:, kick_frame], cameras
        )
    else:
        kick_time = float(known_kick_time)
        kick_frame = int(np.searchsorted(recording.times, kick_time, side="right") - 1)
        players, ball = _positions_at(recording, cameras, kick_time)

    # A body point that fewer than two cameras see cannot be the front one.
    players = np.where(np.isnan(players), -np.inf, players)
    margin = offside_margin(players, ball, n_attackers, receiver)
    return Decision(
        offside=is_offside(margin),
        margin=margin,
        line=offside_line(players, ball, n_attackers),
        kick_frame=kick_frame,
        kick_time=kick_time,
        players=players,
        ball=ball,
    )
