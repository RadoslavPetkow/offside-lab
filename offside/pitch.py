"""Pitch size and coordinate system.

All positions are in metres. x runs along the pitch, y across it, z is height.
The attacking team always plays towards the goal line at x = LENGTH.
"""

LENGTH = 105.0
WIDTH = 68.0
HALFWAY = LENGTH / 2


def line_segments():
    """Pitch markings as straight ground segments ((x1, y1), (x2, y2))."""
    mid = WIDTH / 2
    lines = [
        ((0, 0), (LENGTH, 0)),
        ((0, WIDTH), (LENGTH, WIDTH)),
        ((0, 0), (0, WIDTH)),
        ((LENGTH, 0), (LENGTH, WIDTH)),
        ((HALFWAY, 0), (HALFWAY, WIDTH)),
    ]
    for goal_x, direction in ((0.0, 1), (LENGTH, -1)):
        for depth, half_width in ((16.5, 20.16), (5.5, 9.16)):
            front = goal_x + direction * depth
            lines += [
                ((goal_x, mid - half_width), (front, mid - half_width)),
                ((goal_x, mid + half_width), (front, mid + half_width)),
                ((front, mid - half_width), (front, mid + half_width)),
            ]
    return lines
