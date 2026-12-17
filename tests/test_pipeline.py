import json
import re

import numpy as np
import pytest

from offside.camera import stadium_cameras
from offside.cli import main
from offside.decide import offside_margin
from offside.evaluate import evaluate
from offside.match import make_situation
from offside.observe import record
from offside.pipeline import decide, find_kick_frame


@pytest.mark.parametrize("wanted", [-0.4, -0.02, 0.0, 0.03, 0.5])
def test_situations_have_the_margin_we_asked_for(wanted):
    s = make_situation(3, margin=wanted)
    t = s.kick_time
    got = offside_margin(s.players_at(t), s.ball_at(t), s.n_attackers, s.receiver)
    assert got == pytest.approx(wanted, abs=1e-9)


def test_the_same_seed_gives_the_same_situation():
    a, b = make_situation(5), make_situation(5)
    np.testing.assert_array_equal(a.players_at(0.3), b.players_at(0.3))


def test_the_ball_does_not_jump_at_the_kick():
    s = make_situation(5)
    before, after = s.ball_at(s.kick_time - 1e-6), s.ball_at(s.kick_time + 1e-6)
    np.testing.assert_allclose(before, after, atol=1e-3)


def test_kick_is_the_last_frame_before_the_ball_speeds_up():
    times = np.arange(10) / 50
    x = np.concatenate([np.arange(5) * 0.05, 0.2 + np.arange(1, 6) * 0.4])
    ball = np.column_stack([x, np.zeros(10), np.zeros(10)])
    assert find_kick_frame(ball, times) == 4


def test_one_noisy_frame_is_not_a_kick():
    times = np.arange(10) / 50
    ball = np.zeros((10, 3))
    ball[4, 0] = 1.0
    with pytest.raises(ValueError):
        find_kick_frame(ball, times)


@pytest.mark.parametrize("wanted", [-0.5, 0.5])
def test_clear_situations_are_decided_correctly(wanted):
    cameras = stadium_cameras()
    for seed in range(20):
        s = make_situation(seed, margin=wanted)
        result = decide(record(s, cameras), cameras, s.n_attackers, s.receiver)
        assert result.offside == (wanted > 0)


def test_perfect_pixels_and_a_known_kick_give_almost_no_error():
    report = evaluate(n=50, noise=0, known_kick=True)
    assert report.mean_error_cm < 0.5
    assert report.correct == 1


def test_accuracy_does_not_get_worse():
    report = evaluate(n=200)
    assert report.mean_error_cm < 6
    assert report.correct_clear > 0.98


def test_replay_page_contains_the_situation(tmp_path, capsys):
    out = tmp_path / "replay.html"
    assert main(["replay", "--seed", "4", "--margin-cm", "12", "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r'application/json">(.*?)</script>', page, re.S).group(1))
    assert data["trueMargin"] == pytest.approx(0.12)
    assert len(data["players"]) == len(data["times"])
    assert "decision" in capsys.readouterr().out
