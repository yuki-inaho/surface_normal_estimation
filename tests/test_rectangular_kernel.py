import numpy as np
import pytest

from depth_normals import Camera, EstimatorConfig, Status, WeightedPatch, estimate
from depth_normals.demo import tilted_step


@pytest.mark.parametrize("radius", [1, 4, 12])
def test_sliding_rectangle_preserves_all_diagnostics_and_mask(radius):
    scene = tilted_step((29, 37))
    camera = Camera(scene.camera.fx, scene.camera.fy, scene.camera.cx, scene.camera.cy, 5)
    depth = scene.depth.copy()
    depth[7:12, 8] = np.nan
    depth[15:20, 11:13] = 0
    config = EstimatorConfig(radius=radius, spatial_sigma=None)
    direct = estimate(depth, camera, WeightedPatch(config, kernel="direct"))
    optimized = estimate(depth, camera, WeightedPatch(config), threads=3)
    np.testing.assert_array_equal(optimized.status, direct.status)
    assert optimized.status[8, 8] == Status.INVALID_CENTER
    for field in (
        "normals",
        "gradients",
        "inverse_depth",
        "condition",
        "effective_samples",
        "weight_sum",
        "residual_rms",
    ):
        np.testing.assert_allclose(
            getattr(optimized.patch, field),
            getattr(direct.patch, field),
            atol=2e-10,
            rtol=2e-9,
            err_msg=field,
        )
