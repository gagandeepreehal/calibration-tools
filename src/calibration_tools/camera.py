"""Optional calibrated-camera extrinsics from matched source 3D/image 2D points."""

import numpy as np

from .solver import CalibrationError, _array, _points, _result


def camera_parameters(camera_matrix, distortion_coeffs):
    intrinsic = _array(camera_matrix, (3, 3), "camera_matrix")
    if (intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
            or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-12, rtol=0)
            or abs(intrinsic[0, 1]) > 1e-12 or abs(intrinsic[1, 0]) > 1e-12):
        raise CalibrationError("camera_matrix must be [[fx,0,cx],[0,fy,cy],[0,0,1]] with positive fx,fy")
    distortion = None
    if distortion_coeffs is not None:
        try:
            distortion = np.asarray(distortion_coeffs, dtype=float)
        except (TypeError, ValueError) as exc:
            raise CalibrationError("distortion_coeffs must contain numbers") from exc
        if (distortion.ndim != 1 or len(distortion) not in (4, 5, 8, 12, 14)
                or not np.isfinite(distortion).all()):
            raise CalibrationError("distortion_coeffs must be a finite flat vector of length 4, 5, 8, 12 or 14")
    return intrinsic, distortion


def align_camera(source_points, image_points, camera_matrix, distortion_coeffs=None):
    """Estimate source-to-camera pose using OpenCV's iterative PnP.

    Requires at least six noncoplanar, correctly ordered point matches. Camera
    coordinates are OpenCV's x-right, y-down, z-forward convention.
    """
    source = np.ascontiguousarray(_points(source_points, "source_points", 6))
    image = np.ascontiguousarray(_array(image_points, (len(source), 2), "image_points"))
    intrinsic, distortion = camera_parameters(camera_matrix, distortion_coeffs)
    singular = np.linalg.svd(source - source.mean(axis=0), compute_uv=False)
    if singular[0] == 0 or singular[-1] <= singular[0] * 1e-6:
        raise CalibrationError("camera source_points must span three dimensions; planar/collinear sets are unsupported")
    image_singular = np.linalg.svd(image - image.mean(axis=0), compute_uv=False)
    if image_singular[0] == 0 or image_singular[-1] <= image_singular[0] * 1e-8:
        raise CalibrationError("image_points must span two image dimensions")
    try:
        import cv2
    except ImportError as exc:
        raise CalibrationError("camera mode requires the optional dependency: pip install 'calibration-tools[camera]'") from exc
    try:
        success, rotation_vector, translation = cv2.solvePnP(
            source, image, intrinsic, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        if not success:
            raise CalibrationError("camera pose optimization did not converge")
        rotation, _ = cv2.Rodrigues(rotation_vector)
        translation = translation.reshape(3)
        if (not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-7, rtol=0)
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)):
            raise CalibrationError("camera solver returned an invalid rigid pose")
        camera_points = source @ rotation.T + translation
        if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
            raise CalibrationError("camera solution places source points at nonpositive camera depth")
        projected, jacobian = cv2.projectPoints(source, rotation_vector, translation, intrinsic, distortion)
        projected = projected.reshape(-1, 2)
        if not np.isfinite(projected).all() or not np.isfinite(jacobian).all():
            raise CalibrationError("camera projection is not finite")
        pose_singular = np.linalg.svd(jacobian[:, :6], compute_uv=False)
        if pose_singular[-1] <= max(1e-9, pose_singular[0] * 1e-8):
            raise CalibrationError("camera pose is unobservable or ill-conditioned")
    except cv2.error as exc:
        raise CalibrationError(f"camera pose optimization failed: {exc}") from exc
    residuals = projected - image
    return _result(rotation, translation, residuals,
                   reprojection_rmse_px=float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
                   minimum_camera_depth=float(np.min(camera_points[:, 2])),
                   jacobian_singular_values=pose_singular.tolist())
