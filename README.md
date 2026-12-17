# offside-lab

Decides offside from several cameras, using only geometry. There are no AI
models and no real match footage: every situation is synthetic, so the correct
answer is known and every error can be measured in centimetres.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

offside run --seed 7                      # decide one pass, compare with the truth
offside replay --seed 7 --margin-cm 4     # writes replay.html, open it in a browser
offside evaluate --n 1000                 # accuracy on 1000 situations
pytest
```

`--margin-cm` sets the true answer: positive is offside, negative is onside.

## How it works

1. `match.py` creates a pass: 22 moving players, a ball and an exact kick time.
2. `observe.py` films it with six cameras from `camera.py`, at 50 frames per
   second with one pixel of noise. The kick almost always falls between frames.
3. `triangulate.py` turns the pixels back into 3D points.
4. `pipeline.py` finds the kick from the ball's speed.
5. `decide.py` compares the receiver with the second-last defender and the ball.
6. `replay.py` writes a page that shows the moment from every camera.

## Accuracy today

1000 situations with a true margin between -60 and +60 cm:

| | kick found by the system | true kick time given |
|---|---|---|
| mean margin error | 4.1 cm | 1.5 cm |
| worst margin error | 18.0 cm | 6.8 cm |
| correct, margin over 10 cm | 100.0% | 100.0% |
| correct, margin under 10 cm | 73.7% | 91.4% |

Reproduce with `offside evaluate` and `offside evaluate --known-kick`. Most of
the error comes from not knowing when the ball was kicked, not from where the
players are.

`offside replay --seed 7 --margin-cm 4` shows it. The receiver is 4 cm offside,
but the system uses a frame 10 ms before the kick and says onside.

## What it does not do yet

- The kick can only be a whole frame, never a moment between two frames.
- Camera positions are given. They are not worked out from the pitch lines.
- Every camera knows which player each point belongs to.
- Players never hide each other.
- The decision has no margin of error.
- At 100 frames per second the kick detection gets worse, because pixel noise
  looks like speed.

## How it was made

The idea is mine. This first version was written with an AI coding assistant.

MIT license.
