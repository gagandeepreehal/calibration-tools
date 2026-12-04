import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration_tools import CalibrationError, align_points, calibrate


def known_transform():
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [7, -11, 19], degrees=True).as_matrix()
    matrix[:3, 3] = [0.4, -0.2, 0.7]
    return matrix


def test_ordered_points_recovers_known_transform():
    source = np.random.default_rng(7).normal(size=(30, 3))
    expected = known_transform()
    target = source @ expected[:3, :3].T + expected[:3, 3]
    result = align_points(source, target)
    np.testing.assert_allclose(result["transform_source_to_target"], expected, atol=1e-12)
    assert result["point_distance_rmse"] < 1e-12


def test_planar_noncollinear_points_and_reflection_correction():
    source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    expected = known_transform()
    target = source @ expected[:3, :3].T + expected[:3, 3]
    np.testing.assert_allclose(align_points(source, target)["transform_source_to_target"], expected, atol=1e-12)
    source = np.random.default_rng(10).normal(size=(20, 3))
    target = source * [-1, 1, 1]
    result = align_points(source, target)
    assert np.linalg.det(result["rotation_matrix"]) == pytest.approx(1)
    assert result["point_distance_rmse"] > 0.1


def constraints_request():
    expected = known_transform()
    rotation, translation = expected[:3, :3], expected[:3, 3]
    inverse_points = lambda p: ((np.asarray(p) - translation) @ rotation).tolist()
    x = np.linspace(-1, 1, 10)
    grid = np.array([[a, b, 0] for a in x for b in x])
    request = {"mode": "constraints", "initial_transform": np.eye(4).tolist(),
               "planes": [{"source_points": inverse_points(grid), "target_plane": [0, 0, 2, 0]}],
               "edges": []}
    for target, direction in [(np.c_[x, x * 0, x * 0], [1, 0, 0]),
                              (np.c_[x * 0, x, x * 0], [0, 3, 0])]:
        request["edges"].append({"source_points": inverse_points(target),
                                  "target_point": [0, 0, 0], "target_direction": direction})
    return request, expected


def test_plane_edge_constraints_recover_transform():
    request, expected = constraints_request()
    result = calibrate(request)
    np.testing.assert_allclose(result["transform_source_to_target"], expected, atol=1e-8)
    assert result["residual_component_rmse"] < 1e-9


def test_bare_plane_is_rejected_as_unobservable():
    request, _ = constraints_request()
    request["edges"] = []
    with pytest.raises(CalibrationError, match="unobservable"):
        calibrate(request)


@pytest.mark.parametrize("source,target", [
    ([[0, 0, 0]] * 3, [[1, 1, 1]] * 3),
    ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
    ([[0, 0, 0], [1, 0, 0], [0, 1, float("nan")]], [[0, 0, 0]] * 3),
    ([[0, 0], [1, 0], [0, 1]], [[0, 0, 0]] * 3),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0]] * 4),
])
def test_invalid_points(source, target):
    with pytest.raises(CalibrationError):
        align_points(source, target)


@pytest.mark.parametrize("change", ["zero_normal", "zero_direction", "reflection", "empty", "missing"])
def test_invalid_constraints(change):
    request, _ = constraints_request()
    if change == "zero_normal":
        request["planes"][0]["target_plane"] = [0, 0, 0, 1]
    elif change == "zero_direction":
        request["edges"][0]["target_direction"] = [0, 0, 0]
    elif change == "reflection":
        request["initial_transform"][0][0] = -1
    elif change == "empty":
        request["planes"], request["edges"] = [], []
    else:
        del request["initial_transform"]
    with pytest.raises(CalibrationError):
        calibrate(request)


def test_cli_example_and_failure(tmp_path):
    fixture = Path(__file__).parents[1] / "examples" / "points.json"
    output = tmp_path / "result.json"
    completed = subprocess.run([sys.executable, "-m", "calibration_tools", str(fixture), "-o", str(output)],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text())
    expected = json.loads(fixture.with_name("expected.json").read_text())
    np.testing.assert_allclose(result["transform_source_to_target"], expected["transform_source_to_target"], atol=1e-12)
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"source_points": []}')
    failure = subprocess.run([sys.executable, "-m", "calibration_tools", str(invalid)], capture_output=True, text=True)
    assert failure.returncode == 2
    assert "Traceback" not in failure.stderr
