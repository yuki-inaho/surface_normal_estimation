import numpy as np
import pytest

from depth_normals import Camera, EstimatorConfig, Status, WeightedPatch, estimate
from depth_normals.demo import tilted_step
from depth_normals.synthetic import corrupt_scene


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


@pytest.mark.parametrize("spatial_sigma", [None, 2.0], ids=["uniform", "gaussian"])
def test_rectangular_kernels_preserve_vga_diagnostics(spatial_sigma):
    scene = corrupt_scene(
        tilted_step((480, 640)), noise_sigma=0.002, missing_fraction=0.03, seed=37
    )
    depth = np.round(scene.depth, 3)  # Millimetre quantisation, expressed in metres.
    config = EstimatorConfig(radius=4, spatial_sigma=spatial_sigma)
    direct = estimate(depth, scene.camera, WeightedPatch(config, kernel="direct"), threads=2)
    fast = estimate(depth, scene.camera, WeightedPatch(config), threads=2)
    np.testing.assert_array_equal(fast.status, direct.status)
    assert fast.valid.sum() > depth.size * 0.95
    # Compare unit-vector components absolutely, including those close to zero.
    np.testing.assert_allclose(fast.normals, direct.normals, atol=1e-8, rtol=0)
    for field in ("gradients", "inverse_depth", "condition", "effective_samples", "weight_sum"):
        np.testing.assert_allclose(
            getattr(fast.patch, field),
            getattr(direct.patch, field),
            atol=1e-11,
            rtol=1e-11,
            err_msg=field,
        )
    # RMS is recovered from centred second moments. Limit relative drift to
    # 0.1 ppm, with an absolute floor of 1e-12 m^-1 for near-planar patches.
    np.testing.assert_allclose(
        fast.patch.residual_rms,
        direct.patch.residual_rms,
        atol=1e-12,
        rtol=1e-7,
    )


def test_rectangle_fallback_respects_missing_neighbors():
    # A missing interior neighbor puts the covariance ratio near the threshold,
    # sending this otherwise rectangular patch to the general weighted fit.
    scene = tilted_step((19, 25))
    depth = scene.depth.copy()
    depth[8, 9] = np.nan
    depth[9, 10] *= 0.7
    config = EstimatorConfig(radius=2, spatial_sigma=None, min_eigen_ratio=0.8)
    direct = estimate(depth, scene.camera, WeightedPatch(config, kernel="direct"))
    fast = estimate(depth, scene.camera, WeightedPatch(config))
    assert direct.valid[9, 9] and direct.patch.effective_samples[9, 9] == 24
    np.testing.assert_array_equal(fast.status, direct.status)
    np.testing.assert_allclose(
        fast.patch.effective_samples, direct.patch.effective_samples, atol=1e-12
    )
    np.testing.assert_allclose(fast.normals, direct.normals, atol=1e-11)


@pytest.mark.parametrize(("radius", "min_ratio"), [(16, 1e-8), (17, 1e-8), (4, 0.6)])
def test_compact_clipped_window_matches_full_on_dense_skewed_image(radius, min_ratio):
    rng = np.random.default_rng(1410)
    depth = rng.uniform(1.0, 1.1, (37, 47))
    camera = Camera(100, 95, 17, 19, skew=60)
    config = EstimatorConfig(radius=radius, spatial_sigma=None, min_eigen_ratio=min_ratio)
    full = estimate(depth, camera, WeightedPatch(config))
    compact = WeightedPatch(config, diagnostics=False)
    for dtype in (np.float32, np.float64):
        out = np.empty((*depth.shape, 3), dtype=dtype)
        result = estimate(depth, camera, compact, out=out)
        np.testing.assert_array_equal(result.status, full.status)
        np.testing.assert_allclose(out, full.normals, rtol=0, atol=max(np.finfo(dtype).eps, 2e-13))
