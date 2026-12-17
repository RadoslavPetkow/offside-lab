"""Writes one self-contained HTML page that replays a situation."""

import json
from pathlib import Path

import numpy as np

from . import pitch
from .camera import IMAGE_HEIGHT, IMAGE_WIDTH
from .match import BODY_NAMES
from .triangulate import triangulate

TEMPLATE = Path(__file__).with_name("replay_template.html")


def _rounded(array, digits=3):
    array = np.asarray(array, dtype=float)
    return np.where(np.isfinite(array), np.round(array, digits), None).tolist()


def replay_data(cameras, situation, recording, decision, true_margin):
    return {
        "size": [IMAGE_WIDTH, IMAGE_HEIGHT],
        "pitch": {"length": pitch.LENGTH, "width": pitch.WIDTH, "lines": pitch.line_segments()},
        "cameras": [
            {
                "name": camera.name,
                "position": camera.position.tolist(),
                "R": camera.R.tolist(),
                "focal": camera.focal,
            }
            for camera in cameras
        ],
        "body": BODY_NAMES,
        "times": _rounded(recording.times, 4),
        "players": _rounded(triangulate(recording.players, recording.players_seen, cameras)),
        "ball": _rounded(triangulate(recording.ball, recording.ball_seen, cameras)),
        "nAttackers": situation.n_attackers,
        "receiver": situation.receiver,
        "kickFrame": decision.kick_frame,
        "trueKick": round(situation.kick_time, 4),
        "line": round(decision.line, 4),
        "margin": round(decision.margin, 4),
        "trueMargin": round(true_margin, 4),
    }


def write_replay(path, cameras, situation, recording, decision, true_margin):
    data = json.dumps(replay_data(cameras, situation, recording, decision, true_margin))
    Path(path).write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data), encoding="utf-8"
    )
