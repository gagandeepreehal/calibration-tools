"""Fit the dominant plane in a target point-cloud crop."""
import numpy as np

from .solver import CalibrationError


def find_plane(points, threshold):
    rng = np.random.default_rng(0)
    sample = points if len(points) <= 4000 else points[rng.choice(len(points), 4000, replace=False)]
    best = None
    best_count = 0
    for _ in range(1000):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        direction = np.cross(b - a, c - a)
        length = np.linalg.norm(direction)
        if length <= 1e-12:
            continue
        normal = direction / length
        offset = a @ normal
        count = np.count_nonzero(np.abs(sample @ normal - offset) <= threshold)
        if count > best_count:
            best, best_count = (normal, offset), count
            if count == len(sample):
                break
    if best is None or best_count < max(8, len(sample) / 2):
        raise CalibrationError("could not find a dominant plane in the LiDAR target; narrow lidar_bounds")
    normal, offset = best
    inliers = points[np.abs(points @ normal - offset) <= threshold]
    if len(inliers) < 8:
        raise CalibrationError("LiDAR target plane needs at least eight returns")
    origin = inliers.mean(axis=0)
    _, singular, basis = np.linalg.svd(inliers - origin, full_matrices=False)
    if singular[1] <= singular[0] * 1e-5:
        raise CalibrationError("LiDAR target points are collinear")
    return inliers, origin, basis[:2]
