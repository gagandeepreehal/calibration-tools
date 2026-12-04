"""Proper rigid alignment and signed plane/edge residual optimization.

The plane/edge workflow follows the original calibration formulation,
reimplemented for explicit inputs without capture extraction or rig dependencies.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class CalibrationError(ValueError):
    """Invalid, degenerate, or unobservable calibration input."""


def _array(value, shape, name):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{name} must contain numbers") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise CalibrationError(f"{name} must be finite with shape {shape}")
    return result


def _points(value, name, minimum=1):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{name} must contain numbers") from exc
    if (result.ndim != 2 or result.shape[1] != 3
            or len(result) < minimum or not np.isfinite(result).all()):
        raise CalibrationError(f"{name} must be a finite N x 3 array, N >= {minimum}")
    return result


def _transform(value):
    matrix = _array(value, (4, 4), "initial_transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7, rtol=0)):
        raise CalibrationError("initial_transform must be a proper rigid 4 x 4 transform")
    return matrix


def _result(rotation, translation, residuals, **extra):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return {
        "transform_source_to_target": matrix.tolist(),
        "rotation_matrix": rotation.tolist(),
        "translation": translation.tolist(),
        "residual_component_rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "residual_count": int(residuals.size),
        **extra,
    }


def align_points(source_points, target_points):
    """Fit target = R @ source + t for ordered 3D pairs (no scale fitting)."""
    source = _points(source_points, "source_points", 3)
    target = _points(target_points, "target_points", 3)
    if source.shape != target.shape:
        raise CalibrationError("source_points and target_points must have equal shape")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    a, b = source - source_center, target - target_center
    for points in (a, b):
        singular = np.linalg.svd(points, compute_uv=False)
        if singular[0] == 0 or singular[1] <= singular[0] * 1e-8:
            raise CalibrationError("point pairs must span at least two directions (not collinear)")
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    translation = target_center - rotation @ source_center
    residuals = source @ rotation.T + translation - target
    return _result(rotation, translation, residuals,
                   point_distance_rmse=float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))))


def align_constraints(planes, edges, initial_transform):
    """Locally fit source points to target planes and target infinite lines.

    Planes use ax+by+cz+d=0; edge directions need not be unit length.
    A close initial transform is required. A rank-six residual Jacobian is
    required at the fitted solution; a single bare plane is insufficient.
    """
    if not isinstance(planes, list) or not isinstance(edges, list):
        raise CalibrationError("planes and edges must be lists")
    prepared_planes, prepared_edges = [], []
    for i, plane in enumerate(planes):
        points = _points(plane["source_points"], f"planes[{i}].source_points")
        coefficients = _array(plane["target_plane"], (4,), f"planes[{i}].target_plane")
        length = np.linalg.norm(coefficients[:3])
        if length <= 1e-12:
            raise CalibrationError("target plane normal must be nonzero")
        prepared_planes.append((points, coefficients / length))
    for i, edge in enumerate(edges):
        points = _points(edge["source_points"], f"edges[{i}].source_points")
        anchor = _array(edge["target_point"], (3,), f"edges[{i}].target_point")
        direction = _array(edge["target_direction"], (3,), f"edges[{i}].target_direction")
        length = np.linalg.norm(direction)
        if length <= 1e-12:
            raise CalibrationError("target edge direction must be nonzero")
        direction = direction / length
        prepared_edges.append((points, anchor, np.eye(3) - np.outer(direction, direction)))
    if not prepared_planes and not prepared_edges:
        raise CalibrationError("at least one plane or edge constraint is required")
    initial = _transform(initial_transform)

    def residuals(parameters):
        rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
        translation = parameters[3:]
        values = [(points @ rotation.T + translation) @ plane[:3] + plane[3]
                  for points, plane in prepared_planes]
        values += [((points @ rotation.T + translation - anchor) @ projection).ravel()
                   for points, anchor, projection in prepared_edges]
        return np.concatenate(values)

    start = np.r_[Rotation.from_matrix(initial[:3, :3]).as_rotvec(), initial[:3, 3]]
    fit = least_squares(residuals, start, method="trf", max_nfev=2000,
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise CalibrationError(f"optimization failed: {fit.message}")
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if len(singular) < 6 or singular[-1] <= max(1e-9, singular[0] * 1e-6):
        raise CalibrationError("constraints are unobservable or ill-conditioned; need six independent pose constraints")
    return _result(Rotation.from_rotvec(fit.x[:3]).as_matrix(), fit.x[3:], fit.fun,
                   jacobian_singular_values=singular.tolist(),
                   optimizer_evaluations=int(fit.nfev))


def calibrate(data, *, base_dir=None, inspect_target=None):
    """Solve a request and optionally pass a TargetScene to inspect_target."""
    if not isinstance(data, dict):
        raise CalibrationError("input must be an object")
    try:
        mode = data.get("mode", "points")
        if inspect_target is not None and mode != "target":
            raise CalibrationError("scene inspection is available in target mode")
        if mode == "points":
            return {"mode": mode, **align_points(data["source_points"], data["target_points"])}
        if mode == "constraints":
            return {"mode": mode, **align_constraints(data.get("planes", []), data.get("edges", []),
                                                      data["initial_transform"])}
        if mode == "camera":
            from .camera import align_camera
            return {"mode": mode, **align_camera(data["source_points"], data["image_points"],
                                                 data["camera_matrix"], data.get("distortion_coeffs"))}
        if mode == "target":
            from .target import calibrate_target
            return {"mode": mode, **calibrate_target(data, base_dir, inspect_target)}
        raise CalibrationError("mode must be 'points', 'constraints', 'camera' or 'target'")
    except (KeyError, TypeError) as exc:
        raise CalibrationError(f"missing or malformed input field: {exc}") from exc
