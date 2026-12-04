# Calibration Tools

Headless rigid sensor calibration from matched measurements or a synchronized
LiDAR and camera view of a rectangular target. Estimate rotation and translation
from point pairs, 3D to 2D correspondences, or plane and edge constraints.
NumPy and SciPy run the core solvers on CPU. Camera and target modes use the
optional headless OpenCV package and take fixed camera intrinsics.

## Install and run

Python 3.10 or newer:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
calibrate-sensors examples/points.json -o result.json
python examples/check_result.py result.json examples/expected.json
```

The example recovers a 90-degree Z rotation and translation `[0.5, -0.2, 1.0]`
from exact synthetic point pairs. Results contain a 4 x 4
`transform_source_to_target`, its rotation matrix and translation, and residual
diagnostics. The convention is:

```text
target_column = rotation_matrix @ source_column + translation
target_homogeneous = transform_source_to_target @ source_homogeneous
```

All 3D inputs must use the same length unit and consistent axis conventions.
No unit, timestamp or frame conversion is inferred. JSON is read from the given
path; output goes to stdout unless `--output`/`-o` is supplied. Invalid input or
unobservable constraints exits with status 2. `python -m calibration_tools` is an
equivalent entry point.

## Ordered point pairs

Use `"mode": "points"` with `source_points` and `target_points`, equal-length
N x 3 arrays in corresponding order. At least three noncollinear pairs are
required. Planar point sets are supported. The solver uses an SVD rigid fit with
a determinant correction to guarantee a proper rotation (no reflections or
scale). Extra pairs improve noise averaging; incorrect correspondences and
outliers are not rejected automatically.

```python
from calibration_tools import align_points

result = align_points(source_points, target_points)
matrix = result["transform_source_to_target"]
```

`point_distance_rmse` measures Euclidean pair error in the input length unit.
`residual_component_rmse` measures scalar coordinate error, which is the point
distance RMSE divided by sqrt(3) for this mode.

## LiDAR 3D to camera pixels

Install `python -m pip install '.[camera]'`, then run:

```sh
calibrate-sensors examples/camera.json -o camera-result.json
python examples/check_result.py camera-result.json examples/camera-expected.json
```

Use `"mode": "camera"`, `source_points` (N x 3 measured LiDAR-frame positions),
`image_points` (N x 2 matching `[u,v]` pixels in exactly the same order), and
`camera_matrix` (`[[fx,0,cx],[0,fy,cy],[0,0,1]]`, positive focal lengths in pixels).
The fixture shows a complete request. Supply at least six noncoplanar matches
that span all three source dimensions and both image dimensions. A single flat
calibration board pose is deliberately unsupported in this bounded workflow;
use matched points from several depths or board poses, all expressed in the same
fixed LiDAR frame and camera image geometry. Align measurements in time and use
the intrinsics appropriate to the pixel resolution/crop.

Optional `distortion_coeffs` is a flat OpenCV vector of length 4, 5, 8, 12 or 14,
ordered `[k1,k2,p1,p2,k3,k4,k5,k6,s1,s2,s3,s4,tau_x,tau_y]` truncated to the selected
model. Omit the field for already undistorted measurements with their corrected
camera matrix, or a zero-distortion camera. Fisheye-model coefficients are not
supported. Distortion and camera intrinsics are not estimated by this solver.

The [OpenCV iterative PnP method](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)
initializes from the nonplanar matches and refines reprojection error. Output
`transform_source_to_target` maps source/LiDAR positions into the camera frame:
**x right, y down, z forward**. Translation retains the source length unit.
`reprojection_rmse_px` is RMS Euclidean pixel error;
`residual_component_rmse` is RMS scalar pixel-coordinate error. The solver rejects
invalid geometry/intrinsics, ill-conditioned pose Jacobians and solutions placing
any supplied source point at nonpositive camera depth. It returns minimum depth
and pose Jacobian singular values as diagnostics. These checks do not validate
matches, reject outliers or guarantee a globally unique solution. There is no
RANSAC or synchronization/target detection stage.

Python API: `align_camera(source_points, image_points, camera_matrix,
distortion_coeffs=None)` returns the same result fields. The core package imports
without OpenCV; camera mode reports the required extra if it is missing.

## Rectangular target extraction from an image and LiDAR cloud

Use one synchronized view of a complete target with a bright white border
or surface. The camera and LiDAR must both see its four corners. Supply the
measured width and height in the same units as the XYZ cloud. The extraction
follows the camera-edge, camera-plane, LiDAR-plane and LiDAR-edge stages of
the earlier calibration workflow.

```sh
python -m pip install '.[camera]'
python examples/generate_target.py target-example
calibrate-sensors target-example/target.json -o target-example/result.json
```

The example generates a known pose, camera PNG, XYZ `.npy` cloud with outliers,
input JSON, and expected transform. The solver writes the transform and an
optional rectified LiDAR projection overlay. The example uses synthetic data
and assumes synchronized frames.

| Input JSON field | Value |
|---|---|
| `mode` | `target` |
| `image_path` | Camera image readable by OpenCV |
| `point_cloud_path` | Finite N × 3 XYZ NumPy file |
| `camera_matrix`, `distortion_coeffs` | Image-size intrinsics and optional OpenCV distortion, as in camera mode |
| `board` | Object with positive `width` and `height` in cloud units |
| `image_corner_hints` | Two approximate raw-image `[u, v]` positions on the endpoints of the same width edge |
| `lidar_corner_hints` | The same two physical corners, in the same order, as approximate LiDAR XYZ positions |
| `image_roi` | Optional `[x, y, width, height]` crop in rectified pixels containing the whole target |
| `lidar_bounds` | Optional `[[xmin, ymin, zmin], [xmax, ymax, zmax]]` around the whole target |
| `plane_threshold` | Optional positive RANSAC distance in cloud units. Defaults to 2% of the shorter edge. |
| `overlay_path` | Optional output image path |

File paths are relative to the request JSON. The Python API accepts
`calibrate(request, base_dir=...)`. The hints identify physical corners
and resolve the rectangle's orientation. They do not replace detected edge
geometry. Use the image crop to isolate the white target and the LiDAR bounds
to make the target the dominant plane. Sparse, clipped or poorly isolated
returns can bias the fitted outline.

The camera estimates the board pose from a white-region contour and planar
PnP. The LiDAR uses RANSAC followed by a plane fit and a rectangular fit to
its projected convex hull. The solver initializes from the matched board
corners and refines with plane and edge constraints. Results include the
LiDAR inlier count, detected corners, and board reprojection RMSE.

### Interactive target inspection

Install the optional Open3D viewer on a machine with a graphical session.
Generate the same synthetic target and open the 3D point cloud and image
diagnostics.

```sh
python -m pip install '.[viewer]'
python examples/generate_target.py target-example
calibrate-sensors target-example/target.json --display-pcd --display-image \
  -o target-example/result.json
```

The 3D window displays the cropped LiDAR cloud and board inliers in camera
coordinates, the initial and refined LiDAR outlines, the camera-detected
outline and its plane normal. The image window shows the rectified
camera view with projected LiDAR inliers. If both flags are set, close the
3D window to open the image. These options apply to target mode.

To inspect the geometry on another machine or run on a headless server,
use `--export-scene target-example/scene` without either display flag. It
writes PLYs for the cloud, board inliers, both LiDAR outlines, the camera
outline and its normal. The viewer extra is also needed for PLY export.
Core calibration and PNG overlays use the existing headless path.

[Open3D visualization controls](https://www.open3d.org/docs/release/tutorial/visualization/visualization.html)

## Plane and edge refinement

Use `"mode": "constraints"` and an `initial_transform` containing a proper
4 x 4 source-to-target rigid transform. Supply `planes`, `edges`, or both:

```json
{
  "mode": "constraints",
  "initial_transform": [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]],
  "planes": [{
    "source_points": [[0,0,0], [1,0,0], [0,1,0]],
    "target_plane": [0,0,1,0]
  }],
  "edges": [{
    "source_points": [[0,0,0], [1,0,0]],
    "target_point": [0,0,0],
    "target_direction": [1,0,0]
  }, {
    "source_points": [[0,0,0], [0,1,0]],
    "target_point": [0,0,0],
    "target_direction": [0,1,0]
  }]
}
```

`target_plane` is `[a,b,c,d]` for `ax+by+cz+d=0`. Each edge is an **infinite
3D line** defined by an anchor and direction, not a bounded segment. Normals and
directions are normalized internally; they must be nonzero. The plane/edge
residuals are signed plane distances and orthogonal line displacement vectors.
Least squares squares these residuals once, giving each source point equal
distance weight. More samples on a feature increase that feature's influence.
There is no robust loss or statistical weighting.

This is local nonlinear refinement: provide a reasonably close starting pose,
for example from ordered point pairs. Optimizer convergence and a full-rank
six-parameter Jacobian are checked. A bare single plane leaves in-plane
translation and normal-axis rotation unresolved and is rejected. Multiple
independent planes or nonparallel matched edges can supply the missing
constraints. Rank is rejected when the smallest singular value is at most
`max(1e-9, largest * 1e-6)`; the check depends on coordinate scale and conditioning.
Returned singular values help inspect marginal configurations. Full local rank
does not establish global uniqueness or correct feature matches.

For this mode `residual_component_rmse` combines one scalar per plane point and
three projected components per line point. It is not an uncertainty estimate or
a direct comparison to point-pair RMSE. Inspect residuals and independent held-out
correspondences when evaluating a real calibration.

## Development and scope

```sh
python -m pip install '.[test,camera]'
python -m pytest -q
python -m build
```

CI targets Python 3.10 and 3.12 and builds/installs a wheel into a clean environment
before checking the synthetic CLI result. Tests cover known-transform recovery,
planar 3D pairs, proper rotations, plane/edge recovery, distorted camera projection
recovery, nonpositive camera depth, degeneracy and invalid data. The target
tests generate a white-border image and point cloud, recover the known pose,
check the overlay, and reject ambiguous corner hints. With the viewer extra
installed, `python -m pytest tests/test_viewer.py -q` also reads back the
exported Open3D clouds and board edges.
Synthetic checks establish numerical behavior; real sensor accuracy has not
been measured by this standalone edition.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for provenance and
dependency notices. Project-owned code uses [MIT](LICENSE).
