"""Recover the target outline by fitting a rectangle on its LiDAR plane."""
import numpy as np

from .solver import CalibrationError


def extract_lidar_corners(cv2, inliers, origin, basis):
    planar = np.asarray((inliers - origin) @ basis.T, dtype=np.float32)
    hull = cv2.convexHull(planar)
    if len(hull) < 3:
        raise CalibrationError("LiDAR target has insufficient planar extent")
    rectangle = cv2.boxPoints(cv2.minAreaRect(hull))
    return rectangle @ basis + origin


def order_corners(corners, hints, sensor):
    """Start at the two physically corresponding adjacent corners."""
    first, second = np.argmin(np.linalg.norm(corners[None] - hints[:, None], axis=2), axis=1)
    step = (second - first) % 4
    if step not in (1, 3):
        raise CalibrationError(f"{sensor} corner hints must identify two adjacent corners")
    return corners[(first + np.arange(4) * step) % 4]
