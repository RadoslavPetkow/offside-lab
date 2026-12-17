"""Finding a 3D point from its pixels in several cameras.

One pixel only tells us that the point lies somewhere on a ray leaving the
camera. Two or more rays from different places meet (almost) in one point.

For a camera at C with axes r1, r2, r3 (the rows of R), a pixel (u, v) means

    u * r3.(X - C) = r1.(X - C)      v * r3.(X - C) = r2.(X - C)

where u and v are measured from the image centre and divided by the focal
length. Each is one linear equation in X, so every camera adds two. We solve
all of them together with least squares.
"""

import numpy as np

from .camera import IMAGE_HEIGHT, IMAGE_WIDTH


def triangulate(pixels, seen, cameras):
    """Triangulate many points at once.

    pixels: (cameras, ..., 2), seen: (cameras, ...)
    Returns (..., 3) positions. Points seen by fewer than two cameras are NaN.
    """
    shape = pixels.shape[1:-1]
    normal = np.zeros(shape + (3, 3))
    rhs = np.zeros(shape + (3,))

    for camera, pixel, visible in zip(cameras, pixels, seen):
        r1, r2, r3 = camera.R
        u = (pixel[..., 0] - IMAGE_WIDTH / 2) / camera.focal
        v = (pixel[..., 1] - IMAGE_HEIGHT / 2) / camera.focal
        for row in (u[..., None] * r3 - r1, v[..., None] * r3 - r2):
            row = row * visible[..., None]
            normal += row[..., :, None] * row[..., None, :]
            rhs += row * (row @ camera.position)[..., None]

    enough = seen.sum(axis=0) >= 2
    normal[~enough] = np.eye(3)
    points = np.linalg.solve(normal, rhs[..., None])[..., 0]
    points[~enough] = np.nan
    return points
