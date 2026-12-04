from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from calibration_tools.cli import main


def test_viewer_flags_only_apply_to_target_mode(tmp_path, capsys):
    source = Path(__file__).parents[1] / "examples" / "points.json"
    with pytest.raises(SystemExit) as error:
        main([str(source), "--export-scene", str(tmp_path)])
    assert error.value.code == 2
    assert "available in target mode" in capsys.readouterr().err


def test_open3d_scene_exports_aligned_board(tmp_path):
    pytest.importorskip("cv2")
    o3d = pytest.importorskip("open3d")
    generator = run_path(str(Path(__file__).parents[1] / "examples" / "generate_target.py"))
    generator["generate"](tmp_path)

    scene = tmp_path / "scene"
    assert main([str(tmp_path / "target.json"), "--export-scene", str(scene),
                 "-o", str(tmp_path / "result.json")]) == 0
    cloud = o3d.io.read_point_cloud(str(scene / "board-inliers.ply"))
    image_edges = o3d.io.read_line_set(str(scene / "camera-board.ply"))
    lidar_edges = o3d.io.read_line_set(str(scene / "lidar-board.ply"))
    assert len(cloud.points) == 660
    assert len(image_edges.lines) == len(lidar_edges.lines) == 4
    np.testing.assert_allclose(np.asarray(image_edges.points), np.asarray(lidar_edges.points),
                               atol=0.035)
