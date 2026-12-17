"""What the cameras record: noisy pixels, one picture every 1/fps seconds."""

from dataclasses import dataclass

import numpy as np

FPS = 50
PIXEL_NOISE = 1.0


@dataclass
class Recording:
    """Pixels from every camera.

    players: (cameras, frames, players, body points, 2)
    ball:    (cameras, frames, 2)
    The *_seen masks say which of those pixels exist.
    """

    times: np.ndarray
    players: np.ndarray
    players_seen: np.ndarray
    ball: np.ndarray
    ball_seen: np.ndarray


def record(situation, cameras, fps=FPS, noise=PIXEL_NOISE, rng=None):
    """Film a situation. The first frame starts at a fixed time, so the kick
    almost always falls between two frames."""
    rng = rng or np.random.default_rng(situation.seed + 1_000_003)
    times = np.arange(0, situation.duration, 1 / fps)
    players = np.stack([situation.players_at(t) for t in times])
    ball = np.stack([situation.ball_at(t) for t in times])

    player_views = [camera.project(players) for camera in cameras]
    ball_views = [camera.project(ball) for camera in cameras]
    player_pixels = np.stack([pixels for pixels, _ in player_views])
    ball_pixels = np.stack([pixels for pixels, _ in ball_views])
    return Recording(
        times=times,
        players=player_pixels + rng.normal(0, noise, player_pixels.shape),
        players_seen=np.stack([seen for _, seen in player_views]),
        ball=ball_pixels + rng.normal(0, noise, ball_pixels.shape),
        ball_seen=np.stack([seen for _, seen in ball_views]),
    )
