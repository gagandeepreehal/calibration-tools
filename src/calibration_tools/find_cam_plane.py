"""Recover known target geometry in the camera coordinates."""
import numpy as np

from .solver import CalibrationError


def camera_board(cv2, board, image_corners, intrinsic):
    success, vector, translation = cv2.solvePnP(
        board, image_corners, intrinsic, None, flags=cv2.SOLVEPNP_IPPE)
    if not success:
        raise CalibrationError("planar target pose optimization did not converge")
    rotation, _ = cv2.Rodrigues(vector)
    points = board @ rotation.T + translation.reshape(3)
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise CalibrationError("board pose puts a corner at nonpositive camera depth")
    projected = cv2.projectPoints(board, vector, translation, intrinsic, None)[0].reshape(-1, 2)
    rmse = np.sqrt(np.mean(np.sum((projected - image_corners) ** 2, axis=1)))
    if not np.isfinite(rmse) or rmse > 5:
        raise CalibrationError("target corners disagree with the known board dimensions and camera intrinsics")
    return points, float(rmse)
