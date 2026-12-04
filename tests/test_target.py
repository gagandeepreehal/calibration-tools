import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

pytest.importorskip("cv2")

from calibration_tools.cli import main
from calibration_tools.solver import CalibrationError, calibrate


def test_target_cli_recovers_pose_from_image_and_cloud(tmp_path):
    generator = run_path(str(Path(__file__).parents[1] / "examples" / "generate_target.py"))
    expected = generator["generate"](tmp_path)

    assert main([str(tmp_path / "target.json"), "-o", str(tmp_path / "result.json")]) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    recovered = np.array(result["transform_source_to_target"])
    assert np.allclose(recovered, expected, atol=0.035)
    assert result["target_image_corner_rmse_px"] < 2.0
    assert result["lidar_plane_inliers"] >= 650
    assert (tmp_path / "overlay.png").is_file()


def test_target_rejects_unordered_or_duplicate_hints(tmp_path):
    generator = run_path(str(Path(__file__).parents[1] / "examples" / "generate_target.py"))
    generator["generate"](tmp_path)
    request = json.loads((tmp_path / "target.json").read_text())
    request["lidar_corner_hints"][1] = request["lidar_corner_hints"][0]
    with pytest.raises(CalibrationError, match="adjacent"):
        calibrate(request, base_dir=tmp_path)
