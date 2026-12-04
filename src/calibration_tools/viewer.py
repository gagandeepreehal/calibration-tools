"""Optional geometry and image inspection based on Open3D."""
import numpy as np

from .solver import CalibrationError


def _transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _cloud(o3d, points, color):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    return cloud.paint_uniform_color(color)


def _lines(o3d, points, edges, color):
    lines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points), o3d.utility.Vector2iVector(edges))
    return lines.paint_uniform_color(color)


def _geometry(o3d, scene):
    rectangle = [[0, 1], [1, 2], [2, 3], [3, 0]]
    camera = scene.camera_corners
    a, b = camera[1] - camera[0], camera[3] - camera[0]
    size = min(np.linalg.norm(a), np.linalg.norm(b)) / 4
    normal = np.cross(a, b)
    center = camera.mean(axis=0)
    normal_end = center + normal * size / np.linalg.norm(normal)
    return {
        "scene-cloud": _cloud(o3d, _transform(scene.cloud, scene.transform), [0.5, 0.5, 0.5]),
        "board-inliers": _cloud(o3d, _transform(scene.inliers, scene.transform), [0.15, 0.75, 0.85]),
        "lidar-board-initial": _lines(o3d, _transform(scene.lidar_corners, scene.initial_transform),
                                     rectangle, [0.55, 0.55, 0.8]),
        "lidar-board": _lines(o3d, _transform(scene.lidar_corners, scene.transform),
                             rectangle, [0.1, 0.9, 0.8]),
        "camera-board": _lines(o3d, camera, rectangle, [1.0, 0.55, 0.05]),
        "camera-board-normal": _lines(o3d, [center, normal_end], [[0, 1]], [1.0, 0.55, 0.05]),
    }, size


def _show(o3d, title, items):
    window = o3d.visualization.Visualizer()
    if not window.create_window(window_name=title, width=1000, height=700):
        raise CalibrationError("Open3D could not create a window; use a graphical desktop or --export-scene")
    try:
        for item in items:
            if not window.add_geometry(item):
                raise CalibrationError(f"Open3D could not display geometry in {title}")
        window.run()
    finally:
        window.destroy_window()


def inspect_scene(scene, display_cloud=False, display_image=False, export=None):
    """View a calibrated scene or export its geometry for later inspection."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise CalibrationError("scene inspection requires the optional 'viewer' extra") from exc
    if display_cloud or export is not None:
        items, size = _geometry(o3d, scene)
        if export is not None:
            export.mkdir(parents=True, exist_ok=True)
            for name, item in items.items():
                path = str(export / f"{name}.ply")
                writer = o3d.io.write_point_cloud if isinstance(item, o3d.geometry.PointCloud) else o3d.io.write_line_set
                if not writer(path, item):
                    raise CalibrationError(f"could not write scene geometry to {path}")
        if display_cloud:
            axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
            _show(o3d, "LiDAR to camera calibration", [*items.values(), axes])
    if display_image:
        rgb = np.ascontiguousarray(scene.overlay()[:, :, ::-1])
        _show(o3d, "Rectified image with LiDAR inliers", [o3d.geometry.Image(rgb)])
