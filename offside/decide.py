"""The offside rule as geometry.

A player is in an offside position when any body part that can score is closer
to the goal line than both the ball and the second-last opponent, in the
opponents' half. Level is onside.
"""

import numpy as np

from . import pitch


def offside_line(players, ball, n_attackers):
    """x of the offside line: the furthest forward of the second-last
    opponent, the ball and the halfway line."""
    defenders_front = players[n_attackers:, :, 0].max(axis=1)
    second_last = np.sort(defenders_front)[-2]
    return float(max(second_last, ball[0], pitch.HALFWAY))


def offside_margin(players, ball, n_attackers, attacker):
    """How far the attacker is past the line in metres. Positive is offside."""
    front = players[attacker, :, 0].max()
    return float(front - offside_line(players, ball, n_attackers))


def is_offside(margin):
    return margin > 0
