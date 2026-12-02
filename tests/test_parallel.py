import numpy as np
import pytest

from depth_normals import (
    CrossProduct,
    DepthDerivative,
    EstimatorConfig,
    RadiusPCA,
    Status,
    ThreeFilters,
    WeightedPatch,
    estimate,
)
from depth_normals.synthetic import corrupt_scene, step_scene


@pytest.mark.parametrize(
    "method",
    [
        WeightedPatch(EstimatorConfig(spatial_sigma=None)),
        WeightedPatch(EstimatorConfig(path_sigma=0.025)),
        ThreeFilters(),
        ThreeFilters("3f2n+"),
        ThreeFilters("3f2n+corr"),
        ThreeFilters("3f2n+ddm"),
        DepthDerivative(),
        DepthDerivative(dag_tau_m=0.01),
        CrossProduct(),
        RadiusPCA(0.12, 0.03),
    ],
)
def test_parallel_preserves_support_status_and_orientation(method):
    scene = corrupt_scene(step_scene((31, 43)), noise_sigma=0.001, missing_fraction=0.1, seed=122)
    depth = np.asfortranarray(scene.depth)
    depth.flags.writeable = False
    mask = np.ones(depth.shape, dtype=bool)
    mask[10, 15] = False
    single = estimate(depth, scene.camera, method, mask=mask)
    parallel = estimate(depth, scene.camera, method, mask=mask, threads=4)
    np.testing.assert_array_equal(parallel.status, single.status)
    np.testing.assert_array_equal(parallel.normals, single.normals)
    if parallel.support_count is not None:
        np.testing.assert_array_equal(parallel.support_count, single.support_count)
        np.testing.assert_array_equal(parallel.planarity, single.planarity)
    assert parallel.status[10, 15] == Status.INVALID_CENTER
    assert np.isnan(parallel.normals[~parallel.valid]).all()
    normals = parallel.normals[parallel.valid]
    assert normals.size > 0
    rays = scene.camera.rays(depth.shape)[parallel.valid]
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-12)
    assert np.all(np.sum(normals * rays, axis=-1) <= 1e-12)


def test_native_radius_rejects_a_diagnostic_overlapping_the_input():
    from depth_normals import _native

    depth = np.full((7, 7), 2.0)
    n = np.empty((*depth.shape, 3))
    flags = np.empty(depth.shape, dtype=np.uint8)
    support = np.empty(depth.shape, dtype=np.uint64)
    with pytest.raises(ValueError, match="overlap"):
        _native.radius_pca(
            depth, 30, 30, 3, 3, 0, 0.08, 0, 1e-6, 1, False, n, flags, depth, support
        )
