"""Extract the visible quadrilateral of a bright rectangular target."""
import numpy as np

from .solver import CalibrationError


def _fit_edges(cv2, polygon, contour):
    directions = []
    origins = []
    for first, last in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = last - first
        length = np.linalg.norm(edge)
        unit = edge / length
        relative = contour - first
        along = relative @ unit
        across = relative @ [-unit[1], unit[0]]
        samples = contour[(0.12 * length < along) & (along < 0.88 * length) & (np.abs(across) < 3)]
        if len(samples) < 5:
            return polygon
        dx, dy, x, y = cv2.fitLine(samples.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        directions.append(np.array([dx, dy]))
        origins.append(np.array([x, y]))
    corners = []
    for index in range(4):
        system = np.column_stack((directions[index - 1], -directions[index]))
        if abs(np.linalg.det(system)) < 1e-6:
            return polygon
        step = np.linalg.solve(system, origins[index] - origins[index - 1])[0]
        corners.append(origins[index - 1] + step * directions[index - 1])
    refined = np.asarray(corners, dtype=float)
    return refined if np.all(np.linalg.norm(refined - polygon, axis=1) <= 5) else polygon


def extract_image_corners(cv2, image, roi=None):
    x = y = 0
    if roi is not None:
        if not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(type(v) is not int for v in roi):
            raise CalibrationError("image_roi must be integer [x, y, width, height]")
        x, y, width, height = roi
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image.shape[1] or y + height > image.shape[0]:
            raise CalibrationError("image_roi is outside the image")
        image = image[y:y + height, x:x + width]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 220), (180, 70, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        for fraction in (0.008, 0.015, 0.025, 0.035):
            polygon = cv2.approxPolyDP(contour, fraction * perimeter, True)
            if (len(polygon) == 4 and cv2.isContourConvex(polygon)
                    and cv2.contourArea(polygon) >= 100):
                corners = _fit_edges(cv2, polygon[:, 0, :].astype(float), contour[:, 0, :])
                return corners + [x, y]
    raise CalibrationError("could not extract a bright rectangle; select an image_roi around the full target")
