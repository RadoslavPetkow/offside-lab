"""Pinhole cameras: turning 3D points into pixels."""

from dataclasses import dataclass

import numpy as np

from . import pitch

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080


@dataclass(frozen=True)
class Camera:
    """A camera with a known position, direction and focal length.

    R turns world directions into camera directions. The camera looks along
    its own +z axis, +x points right in the image and +y points down.
    """

    name: str
    position: np.ndarray
    R: np.ndarray
    focal: float

    @classmethod
    def look_at(cls, name, position, target, focal):
        position = np.asarray(position, dtype=float)
        forward = np.asarray(target, dtype=float) - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        return cls(name, position, np.stack([right, down, forward]), float(focal))

    def project(self, points):
        """Project (..., 3) world points. Returns (..., 2) pixels and a mask
        that is True where the point is in front of the camera and in frame."""
        local = (np.asarray(points, dtype=float) - self.position) @ self.R.T
        depth = local[..., 2]
        in_front = depth > 0.1
        safe_depth = np.where(in_front, depth, 1.0)
        pixels = np.empty(local.shape[:-1] + (2,))
        pixels[..., 0] = self.focal * local[..., 0] / safe_depth + IMAGE_WIDTH / 2
        pixels[..., 1] = self.focal * local[..., 1] / safe_depth + IMAGE_HEIGHT / 2
        in_frame = (
            (pixels[..., 0] >= 0)
            & (pixels[..., 0] < IMAGE_WIDTH)
            & (pixels[..., 1] >= 0)
            & (pixels[..., 1] < IMAGE_HEIGHT)
        )
        return pixels, in_front & in_frame


def stadium_cameras():
    """Six fixed cameras around the attacking half."""
    target = (80.0, pitch.WIDTH / 2, 0.0)
    places = [
        ("main-left", (58.0, -32.0, 20.0)),
        ("main-centre", (80.0, -34.0, 22.0)),
        ("main-right", (102.0, -32.0, 20.0)),
        ("far-left", (62.0, pitch.WIDTH + 32.0, 20.0)),
        ("far-right", (98.0, pitch.WIDTH + 32.0, 20.0)),
        ("behind-goal", (pitch.LENGTH + 42.0, pitch.WIDTH / 2, 24.0)),
    ]
    return [Camera.look_at(name, pos, target, focal=1900.0) for name, pos in places]
