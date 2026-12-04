"""Create a PNG, XYZ NPY, and calibration request with a known transform."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    width, height = 1.0, 0.7
    matrix = np.array([[900., 0, 320], [0, 910., 240], [0, 0, 1.]])
    corners = np.array([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]])
    board_rotation = np.array([0.2, -0.21, 0.13])
    board_translation = np.array([-0.54, -0.35, 3.4])
    pixels = cv2.projectPoints(corners, board_rotation, board_translation, matrix, None)[0][:, 0]
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    outline = np.rint(pixels * 16).astype(np.int32)
    cv2.fillConvexPoly(image, outline, (255, 255, 255), cv2.LINE_AA, shift=4)
    inset = 0.035
    inner = np.array([[inset, inset, 0], [width - inset, inset, 0],
                      [width - inset, height - inset, 0], [inset, height - inset, 0]])
    inner_pixels = cv2.projectPoints(inner, board_rotation, board_translation, matrix, None)[0][:, 0]
    cv2.fillConvexPoly(image, np.rint(inner_pixels * 16).astype(np.int32), (15, 15, 15),
                      cv2.LINE_AA, shift=4)
    cx, cy = np.meshgrid(np.linspace(0, width, 30), np.linspace(0, height, 22))
    board = np.column_stack((cx.ravel(), cy.ravel(), np.zeros(cx.size)))
    sensor_rotation, _ = cv2.Rodrigues(np.array([-0.18, 0.15, 0.08]))
    translation = np.array([0.15, -0.19, 0.28])
    board_matrix, _ = cv2.Rodrigues(board_rotation)
    def to_lidar(points):
        return (points @ board_matrix.T + board_translation - translation) @ sensor_rotation

    rng = np.random.default_rng(19)
    cloud = np.vstack((to_lidar(board), rng.normal([0, 0, 2], 0.35, (50, 3))))
    cv2.imwrite(str(directory / "board.png"), image)
    np.save(directory / "board.npy", cloud)
    spec = {
        "mode": "target", "image_path": "board.png", "point_cloud_path": "board.npy",
        "camera_matrix": matrix.tolist(), "board": {"width": width, "height": height},
        "image_corner_hints": pixels[:2].tolist(), "lidar_corner_hints": to_lidar(corners[:2]).tolist(),
        "plane_threshold": 0.015, "overlay_path": "overlay.png",
    }
    (directory / "target.json").write_text(json.dumps(spec, indent=2) + "\n")
    expected = np.eye(4)
    expected[:3, :3], expected[:3, 3] = sensor_rotation, translation
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    output = parser.parse_args().directory
    expected = generate(output)
    (output / "target-expected.json").write_text(json.dumps(
        {"transform_source_to_target": expected.tolist()}, indent=2) + "\n")
