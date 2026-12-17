import numpy as np
import pytest

from offside.camera import IMAGE_HEIGHT, IMAGE_WIDTH, Camera, stadium_cameras
from offside.triangulate import triangulate


def see(points, cameras):
    views = [camera.project(points) for camera in cameras]
    return np.stack([pixels for pixels, _ in views]), np.stack([seen for _, seen in views])


def test_camera_puts_its_target_in_the_image_centre():
    camera = Camera.look_at("c", (50, -30, 20), (80, 34, 0), 2000)
    pixel, seen = camera.project([80, 34, 0])
    assert seen
    assert pixel == pytest.approx([IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2])


def test_camera_is_the_right_way_up():
    camera = Camera.look_at("c", (80, -30, 20), (80, 34, 0), 2000)
    (feet, right, head), _ = camera.project([[80, 34, 0], [81, 34, 0], [80, 34, 1.8]])
    assert right[0] > feet[0]
    assert head[1] < feet[1]


def test_camera_does_not_see_behind_itself():
    camera = Camera.look_at("c", (80, -30, 20), (80, 34, 0), 2000)
    _, seen = camera.project([80, -90, 0])
    assert not seen


def test_triangulation_is_exact_without_noise():
    cameras = stadium_cameras()
    points = np.random.default_rng(1).uniform((70, 15, 0), (90, 50, 2), (50, 3))
    pixels, seen = see(points, cameras)
    np.testing.assert_allclose(triangulate(pixels, seen, cameras), points, atol=1e-6)


def test_two_cameras_are_enough_and_one_is_not():
    cameras = stadium_cameras()
    point = np.array([[80.0, 34.0, 1.0]])
    pixels, seen = see(point, cameras)
    seen[:] = False
    seen[0] = True
    assert np.isnan(triangulate(pixels, seen, cameras)).all()
    seen[3] = True
    np.testing.assert_allclose(triangulate(pixels, seen, cameras), point, atol=1e-6)


def test_triangulation_agrees_with_opencv():
    cv2 = pytest.importorskip("cv2")
    cameras = stadium_cameras()[::3]
    points = np.random.default_rng(2).uniform((72, 20, 0), (88, 48, 2), (30, 3))
    pixels, seen = see(points, cameras)
    matrices = []
    for camera in cameras:
        K = np.array([
            [camera.focal, 0, IMAGE_WIDTH / 2],
            [0, camera.focal, IMAGE_HEIGHT / 2],
            [0, 0, 1],
        ])
        matrices.append(K @ np.column_stack([camera.R, -camera.R @ camera.position]))
    homogeneous = cv2.triangulatePoints(*matrices, pixels[0].T, pixels[1].T)
    reference = (homogeneous[:3] / homogeneous[3]).T
    np.testing.assert_allclose(triangulate(pixels, seen, cameras), reference, atol=1e-5)
