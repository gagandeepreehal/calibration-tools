import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from calibration_tools import CalibrationError, align_camera, calibrate


def camera_request():
    source = np.random.default_rng(12).uniform(-1, 1, (24, 3))
    rotation_vector = np.array([0.13, -0.09, 0.2])
    translation = np.array([0.2, -0.1, 4.0])
    intrinsic = np.array([[700., 0, 640], [0, 710, 360], [0, 0, 1]])
    distortion = np.array([0.02, -0.005, 0.001, -0.002, 0.001])
    image, _ = cv2.projectPoints(source, rotation_vector, translation, intrinsic, distortion)
    expected = np.eye(4)
    expected[:3, :3], _ = cv2.Rodrigues(rotation_vector)
    expected[:3, 3] = translation
    return {"mode": "camera", "source_points": source.tolist(),
            "image_points": image.reshape(-1, 2).tolist(), "camera_matrix": intrinsic.tolist(),
            "distortion_coeffs": distortion.tolist()}, expected


def test_camera_recovers_known_distorted_projection():
    request, expected = camera_request()
    result = calibrate(request)
    np.testing.assert_allclose(result["transform_source_to_target"], expected, atol=1e-8)
    assert result["reprojection_rmse_px"] < 1e-7
    assert result["minimum_camera_depth"] > 0
    assert np.linalg.det(result["rotation_matrix"]) == pytest.approx(1)


@pytest.mark.parametrize("change", ["planar", "collinear", "few", "nonfinite", "image_shape",
                                    "image_line", "focal", "skew", "last_row", "distortion_length", "distortion_finite"])
def test_camera_invalid_input(change):
    request, _ = camera_request()
    if change == "planar":
        request["source_points"] = [[p[0], p[1], 0] for p in request["source_points"]]
    elif change == "collinear":
        request["source_points"] = [[p[0], 0, 0] for p in request["source_points"]]
    elif change == "few":
        request["source_points"] = request["source_points"][:5]
        request["image_points"] = request["image_points"][:5]
    elif change == "nonfinite":
        request["source_points"][0][0] = float("inf")
    elif change == "image_shape":
        request["image_points"].pop()
    elif change == "image_line":
        request["image_points"] = [[p[0], 100] for p in request["image_points"]]
    elif change == "focal":
        request["camera_matrix"][0][0] = -100
    elif change == "skew":
        request["camera_matrix"][0][1] = 0.2
    elif change == "last_row":
        request["camera_matrix"][2][2] = 2
    elif change == "distortion_length":
        request["distortion_coeffs"] = [0, 0, 0]
    else:
        request["distortion_coeffs"][0] = float("nan")
    with pytest.raises(CalibrationError):
        calibrate(request)


def test_camera_rejects_solution_behind_camera():
    request, _ = camera_request()
    source = np.asarray(request["source_points"])
    image, _ = cv2.projectPoints(source, np.zeros(3), np.array([0., 0., -5.]),
                                 np.asarray(request["camera_matrix"]), np.asarray(request["distortion_coeffs"]))
    request["image_points"] = image.reshape(-1, 2).tolist()
    with pytest.raises(CalibrationError, match="nonpositive camera depth"):
        calibrate(request)


def test_camera_cli_fixture(tmp_path):
    fixture = Path(__file__).parents[1] / "examples" / "camera.json"
    completed = subprocess.run([sys.executable, "-m", "calibration_tools", str(fixture)],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    actual = json.loads(completed.stdout)
    expected = json.loads(fixture.with_name("camera-expected.json").read_text())
    np.testing.assert_allclose(actual["transform_source_to_target"], expected["transform_source_to_target"], atol=1e-9)
    assert actual["reprojection_rmse_px"] < 1e-8
