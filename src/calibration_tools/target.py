"""Calibrate LiDAR to camera from a synchronized rectangular-board image and cloud."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import camera_parameters
from .find_cam_edges import extract_image_corners
from .find_cam_plane import camera_board
from .find_lidar_edges import extract_lidar_corners, order_corners
from .find_lidar_plane import find_plane
from .solver import CalibrationError, _array, _points, align_constraints, align_points


@dataclass
class TargetScene:
    image: np.ndarray
    intrinsic: np.ndarray
    cloud: np.ndarray
    inliers: np.ndarray
    lidar_corners: np.ndarray
    camera_corners: np.ndarray
    initial_transform: np.ndarray
    transform: np.ndarray

    def overlay(self):
        import cv2

        camera = self.inliers @ self.transform[:3, :3].T + self.transform[:3, 3]
        front = camera[camera[:, 2] > 0]
        projected = front @ self.intrinsic.T
        uv = projected[:, :2] / projected[:, 2:3]
        width, height = self.image.shape[1::-1]
        on_image = uv[(uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < width) & (uv[:, 1] < height)]
        overlay = self.image.copy()
        for x, y in on_image.astype(int):
            cv2.circle(overlay, (x, y), 2, (0, 255, 0), -1)
        return overlay



def calibrate_target(request, base_dir=None, inspect_target=None):
    try:
        import cv2
    except ImportError as exc:
        raise CalibrationError("target mode requires the optional dependency: pip install 'calibration-tools[camera]'") from exc
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    intrinsic, distortion = camera_parameters(request["camera_matrix"], request.get("distortion_coeffs"))
    width, height = _array([request["board"]["width"], request["board"]["height"]], (2,), "board dimensions")
    threshold = float(request.get("plane_threshold", min(width, height) * 0.02))
    if width <= 0 or height <= 0 or not np.isfinite(threshold) or threshold <= 0:
        raise CalibrationError("board dimensions and plane_threshold must be positive")
    board = np.array([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]])
    image_hints = _array(request["image_corner_hints"], (2, 2), "image_corner_hints")
    lidar_hints = _array(request["lidar_corner_hints"], (2, 3), "lidar_corner_hints")
    image = cv2.imread(str(base / request["image_path"]))
    if image is None:
        raise CalibrationError("image_path must point to a readable image")
    cloud = np.load(base / request["point_cloud_path"], allow_pickle=False)
    if not isinstance(cloud, np.ndarray):
        cloud.close()
        raise CalibrationError("point_cloud_path must point to an XYZ NPY array")
    points = _points(cloud, "point cloud", 8)
    if "lidar_bounds" in request:
        low, high = _array(request["lidar_bounds"], (2, 3), "lidar_bounds")
        if np.any(low >= high):
            raise CalibrationError("lidar_bounds must provide increasing minima and maxima")
        points = _points(points[np.all((low <= points) & (points <= high), axis=1)], "cropped point cloud", 8)

    try:
        if distortion is not None:
            image = cv2.undistort(image, intrinsic, distortion)
            image_hints = cv2.undistortPoints(
                image_hints.reshape(-1, 1, 2), intrinsic, distortion, P=intrinsic).reshape(-1, 2)
        pixels = order_corners(extract_image_corners(cv2, image, request.get("image_roi")), image_hints, "image")
        target, reprojection = camera_board(cv2, board, pixels, intrinsic)
        inliers, origin, basis = find_plane(points, threshold)
        source = order_corners(extract_lidar_corners(cv2, inliers, origin, basis), lidar_hints, "LiDAR")
        measured = np.linalg.norm(source[1:3] - source[:2], axis=1)
        if not np.allclose(measured, [width, height], rtol=0.2, atol=threshold):
            raise CalibrationError("LiDAR target edges disagree with the board dimensions or corner order")
        normal = np.cross(target[1] - target[0], target[3] - target[0])
        planes = [{"source_points": inliers[::max(1, len(inliers) // 1000)],
                   "target_plane": [*normal, -normal @ target[0]]}]
        edges = []
        for i, next_index in enumerate((1, 2, 3, 0)):
            edges.append({"source_points": source[[i, next_index]], "target_point": target[i],
                          "target_direction": target[next_index] - target[i]})
        initial = align_points(source, target)["transform_source_to_target"]
        result = align_constraints(planes, edges, initial)
        overlay_path = request.get("overlay_path")
        if overlay_path or inspect_target is not None:
            scene = TargetScene(image, intrinsic, points, inliers, source, target, np.asarray(initial),
                                np.asarray(result["transform_source_to_target"]))
            if overlay_path and not cv2.imwrite(str(base / overlay_path), scene.overlay()):
                raise CalibrationError(f"could not write overlay to {base / overlay_path}")
            if inspect_target is not None:
                inspect_target(scene)
    except cv2.error as exc:
        raise CalibrationError(f"target extraction failed: {exc}") from exc
    return {**result, "lidar_plane_inliers": len(inliers), "target_image_corner_rmse_px": reprojection,
            "rectified_image_corners": pixels.tolist(), "lidar_corners": source.tolist()}
