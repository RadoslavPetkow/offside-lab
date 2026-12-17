import numpy as np
import pytest

from offside.decide import is_offside, offside_margin


def margin(attacker, defenders, ball=60.0):
    """Each player is one body point at the given x."""
    players = np.zeros((1 + len(defenders), 1, 3))
    players[:, 0, 0] = [attacker, *defenders]
    return offside_margin(players, np.array([ball, 0, 0]), n_attackers=1, attacker=0)


def test_past_the_second_last_defender_is_offside():
    assert margin(81, [100, 80, 70]) == pytest.approx(1)


def test_behind_the_second_last_defender_is_onside():
    assert margin(79, [100, 80, 70]) == pytest.approx(-1)


def test_level_is_onside():
    assert not is_offside(margin(80, [100, 80]))


def test_the_goalkeeper_is_not_always_the_last_defender():
    assert margin(85, [70, 90, 80]) == pytest.approx(5)


def test_behind_the_ball_is_onside():
    assert margin(90, [100, 80], ball=91) == pytest.approx(-1)


def test_own_half_is_onside():
    assert margin(50, [100, 40], ball=30) < 0


def test_the_most_forward_body_part_counts():
    players = np.zeros((3, 2, 3))
    players[0, :, 0] = [79, 80.2]
    players[1, :, 0] = [100, 100]
    players[2, :, 0] = [80, 79]
    assert offside_margin(players, np.zeros(3), 1, 0) == pytest.approx(0.2)
