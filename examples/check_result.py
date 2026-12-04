"""Validate the installed CLI's synthetic known-transform result."""
import json
import sys

import numpy as np

with open(sys.argv[1]) as stream:
    actual = json.load(stream)
with open(sys.argv[2]) as stream:
    expected = json.load(stream)
np.testing.assert_allclose(actual["transform_source_to_target"],
                           expected["transform_source_to_target"], atol=1e-10)
error = actual.get("point_distance_rmse", actual.get("reprojection_rmse_px"))
assert error < 1e-8
print("Known transform recovered; RMSE < 1e-8")
