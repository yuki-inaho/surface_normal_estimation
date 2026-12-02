"""Parity of compact rectangular fits at clipped windows and fallback boundaries."""

import numpy as np
import pytest

from depth_normals import Camera, Estimator, EstimatorConfig, WeightedPatch


@pytest.mark.parametrize("radius", [1, 4, 12, 13])
@pytest.mark.parametrize("eigen_ratio", [0, 0.019, 0.021])
def test_compact_uniform_rectangles_with_irregular_support(radius, eigen_ratio):
    rng = np.random.default_rng(2943)
    shape = (53, 143)
    depth = rng.uniform(0.7, 2.9, shape)
    depth[rng.random(shape) < 0.1] = np.nan
    depth[8:29, 44:111] = np.nan
    depth[16, 60:90] = 1  # Only collinear observations remain in small windows.
    camera = Camera(211, 206, 70.2, 25.4, 7)
    cfg = EstimatorConfig(radius=radius, spatial_sigma=None, min_eigen_ratio=eigen_ratio)
    full = Estimator(camera, WeightedPatch(cfg), threads=2).estimate(depth)
    engine = Estimator(camera, WeightedPatch(cfg, diagnostics=False), threads=2)
    for dtype, tolerance in ((np.float32, 4e-8), (np.float64, 1e-11)):
        compact = engine.estimate(depth, out=np.empty((*shape, 3), dtype))
        np.testing.assert_array_equal(compact.status, full.status)
        np.testing.assert_allclose(compact.normals, full.normals, atol=tolerance, rtol=0)


def test_compact_normalization_handles_extreme_calibration():
    camera = Camera(1e250, 2e250, 20, 11)
    rng = np.random.default_rng(73)
    depth = rng.uniform(1.1, 1.9, (21, 47))
    depth[5, 17] = np.nan
    cfg = EstimatorConfig(radius=4, spatial_sigma=None)
    full = Estimator(camera, WeightedPatch(cfg)).estimate(depth)
    compact = Estimator(camera, WeightedPatch(cfg, diagnostics=False)).estimate(depth)
    np.testing.assert_array_equal(compact.status, full.status)
    np.testing.assert_allclose(compact.normals, full.normals, atol=4e-8, rtol=0)
