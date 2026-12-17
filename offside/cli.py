"""Command line: run one situation, measure many, or write a replay page."""

import argparse
from pathlib import Path

from .camera import stadium_cameras
from .evaluate import evaluate
from .match import make_situation
from .observe import FPS, PIXEL_NOISE, record
from .pipeline import decide
from .replay import write_replay


def _add_situation_options(parser):
    parser.add_argument("--seed", type=int, default=7, help="which random situation")
    parser.add_argument(
        "--margin-cm", type=float, help="true offside margin; positive means offside"
    )
    _add_camera_options(parser)


def _add_camera_options(parser):
    parser.add_argument("--fps", type=float, default=FPS)
    parser.add_argument("--noise", type=float, default=PIXEL_NOISE, help="pixel noise")


def _solve(args):
    margin = None if args.margin_cm is None else args.margin_cm / 100
    cameras = stadium_cameras()
    situation = make_situation(args.seed, margin=margin)
    recording = record(situation, cameras, fps=args.fps, noise=args.noise)
    decision = decide(recording, cameras, situation.n_attackers, situation.receiver)
    return cameras, situation, recording, decision


def _true_margin(situation):
    from .decide import offside_margin

    t = situation.kick_time
    return offside_margin(
        situation.players_at(t), situation.ball_at(t), situation.n_attackers, situation.receiver
    )


def _word(margin):
    return "OFFSIDE" if margin > 0 else "onside"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="offside", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="decide one situation and compare with the truth")
    _add_situation_options(run)

    measure = commands.add_parser("evaluate", help="measure accuracy on many situations")
    measure.add_argument("--n", type=int, default=1000)
    measure.add_argument(
        "--known-kick", action="store_true", help="use the true kick time, to isolate its effect"
    )
    _add_camera_options(measure)

    show = commands.add_parser("replay", help="write a replay page for the browser")
    _add_situation_options(show)
    show.add_argument("--out", type=Path, default=Path("replay.html"))

    args = parser.parse_args(argv)

    if args.command == "evaluate":
        print(evaluate(args.n, fps=args.fps, noise=args.noise, known_kick=args.known_kick))
        return 0

    cameras, situation, recording, decision = _solve(args)
    truth = _true_margin(situation)
    print(f"decision   {_word(decision.margin):8} {decision.margin * 100:+6.1f} cm")
    print(f"truth      {_word(truth):8} {truth * 100:+6.1f} cm")
    print(
        f"kick       frame {decision.kick_frame} at {decision.kick_time * 1000:.0f} ms, "
        f"really {situation.kick_time * 1000:.1f} ms"
    )
    if args.command == "replay":
        write_replay(args.out, cameras, situation, recording, decision, truth)
        print(f"replay     {args.out}")
    return 0
