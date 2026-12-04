# Licensing and provenance

Project-owned code is licensed under the MIT license in LICENSE.

This standalone edition succeeds Minus Zero's sensor calibration
prototype. It includes the general plane/edge alignment formulation and
portable camera and LiDAR target extraction stages. Generic image paths,
XYZ arrays, crop bounds and board dimensions take the place of rig-specific
paths and calibration settings. The repository contains project-owned code.

NumPy, SciPy, optional opencv-python-headless and Open3D, setuptools, wheel, pytest and build are separately installed public
dependencies or development tools. Each retains its own upstream license; the
project's MIT grant does not relicense those distributions. Their notices travel
with their respective installed distributions.
