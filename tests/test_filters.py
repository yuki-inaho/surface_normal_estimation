import numpy as np
import pytest

from depth_normals import Camera, Status, ThreeFilters, estimate
from depth_normals.synthetic import plane_scene


@pytest.mark.parametrize("mode", ["3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"])
@pytest.mark.parametrize("normal", [(0, 0, -1), (0.4, -0.25, -1)])
def test_three_filters_modes_recover_planes(mode, normal):
    scene = plane_scene((35, 49), normal=normal)
    depth = scene.depth.copy()
    depth[14, 16] = np.nan
    result = estimate(depth, scene.camera, ThreeFilters(mode))
    assert result.status[14, 16] == Status.INVALID_CENTER
    assert np.isnan(result.normals[14, 16]).all()
    use = np.s_[3:12, 2:-2]
    assert result.valid[use].all()
    np.testing.assert_allclose(result.normals[use], scene.truth_normals[use], atol=4e-4)
    assert np.all(
        np.sum(result.normals[result.valid] * scene.camera.rays(depth.shape)[result.valid], axis=-1)
        <= 0
    )


def test_three_filters_rejects_unsupported_skew_and_handles_tiny_image():
    with pytest.raises(ValueError, match="skew"):
        estimate(np.ones((3, 3)), Camera(40, 40, 1, 1, 1), ThreeFilters())
    result = estimate(np.ones((1, 1)), Camera(40, 40, 0, 0), ThreeFilters())
    assert result.status[0, 0] == Status.INSUFFICIENT_SUPPORT


@pytest.mark.parametrize("mode", ["3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"])
def test_three_filters_has_same_output_for_equivalent_metres_and_millimetres(mode):
    raw = np.random.default_rng(6).integers(800, 4500, size=(27, 35), dtype=np.uint16)
    raw[14, 10] = 65535
    metres = raw.astype(np.float64) / 1000.0
    metres[14, 10] = np.nan
    camera = Camera(30, 29, 16, 14)
    from_mm = estimate(raw, camera, ThreeFilters(mode), unit="mm")
    from_m = estimate(metres, camera, ThreeFilters(mode), unit="m")
    np.testing.assert_array_equal(from_mm.status, from_m.status)
    np.testing.assert_array_equal(from_mm.normals, from_m.normals)


def test_cross_product_and_derivative_use_general_camera_matrix():
    from depth_normals import CrossProduct, DepthDerivative

    camera = Camera(44, 51, 17, 12, 4.0)
    scene = plane_scene((25, 35), camera=camera, normal=(0.3, -0.2, -1))
    for method, tolerance in [(CrossProduct(), 1e-12), (DepthDerivative(), 4e-5)]:
        result = estimate(scene.depth, camera, method)
        assert result.valid[1:-1, 1:-1].all()
        assert not result.valid[[0, -1]].any()
        np.testing.assert_allclose(
            result.normals[result.valid], scene.truth_normals[result.valid], atol=tolerance
        )


def test_dag_uses_same_side_of_depth_step():
    from depth_normals import DepthDerivative

    depth = np.full((13, 19), 2.0)
    depth[:, 10:] = 2.8
    camera = Camera(32, 32, 9, 6)
    plain = estimate(depth, camera, DepthDerivative())
    dag = estimate(depth, camera, DepthDerivative(dag_tau_m=0.01, dag_cutoff_m=0.02))
    assert abs(plain.normals[6, 9, 0]) > 0.5
    np.testing.assert_array_equal(dag.normals[6, 9:11], [[0, 0, -1], [0, 0, -1]])
    depth[6, 10] = np.nan
    missing = estimate(depth, camera, DepthDerivative(dag_tau_m=0.01))
    assert missing.status[6, 10] == Status.INVALID_CENTER
