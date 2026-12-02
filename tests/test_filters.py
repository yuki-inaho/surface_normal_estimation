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


@pytest.mark.parametrize("mode", ["3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"])
def test_sobel_preserves_constant_depth(mode):
    depth = np.full((11, 11), 1.5)
    result = estimate(depth, Camera(580, 585, 5, 5), ThreeFilters(mode, gradient="sobel"))
    expected = np.zeros((9, 9, 3))
    expected[..., 2] = -1
    np.testing.assert_array_equal(result.normals[1:-1, 1:-1], expected)


@pytest.mark.parametrize("axis", [0, 1])
def test_sobel_has_no_gradient_along_constant_rows_or_columns(axis):
    y, x = np.indices((11, 11))
    depth = 1.0 / (0.7 + 0.001 * (y if axis == 0 else x))
    result = estimate(depth, Camera(80, 75, 5, 5), ThreeFilters(gradient="sobel"))
    assert result.valid[1:-1, 1:-1].all()
    np.testing.assert_array_equal(result.normals[1:-1, 1:-1, axis], 0)


def test_correlation_refinement_selects_minimum_kendall_extent_in_full_window():
    depth = np.random.default_rng(914).integers(7, 14, (7, 7)).astype(np.float32) / 4
    camera = Camera(80, 75, 3, 3)
    base = estimate(depth, camera, "3f2n")
    refined = estimate(depth, camera, "3f2n+corr")
    extents = {}
    for y in range(2, 5):
        for x in range(2, 5):
            patch = depth[y - 1 : y + 2, x - 1 : x + 2]
            far = np.count_nonzero(patch > depth[y, x])
            near = np.count_nonzero(patch < depth[y, x])
            extents[y, x] = abs(far - near) / (far + near)
    assert min(extents, key=extents.get) == (4, 4)  # Balanced diagonal candidate.
    assert extents[4, 4] == 0 and extents[2, 2] == 1
    np.testing.assert_array_equal(refined.normals[3, 3], base.normals[4, 4])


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


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_metric_similarity_preserves_local_normals(scale):
    from depth_normals import CrossProduct, DepthDerivative

    camera = Camera(5, 7, 3, 3, 0.25)
    v, u = np.indices((7, 8))
    depth = 1 / (1 + 0.037 * u - 0.022 * v)
    depth[5, 2] = np.nan
    for method, scaled_method in (
        (CrossProduct(), CrossProduct()),
        (DepthDerivative(), DepthDerivative()),
        (DepthDerivative(0.01, 0.03), DepthDerivative(0.01 * scale, 0.03 * scale)),
    ):
        reference = estimate(depth, camera, method)
        scaled = estimate(depth * scale, camera, scaled_method)
        np.testing.assert_array_equal(scaled.status, reference.status)
        np.testing.assert_allclose(scaled.normals, reference.normals, atol=1e-13)


@pytest.mark.parametrize("hole,cutoff", [(False, 100.0), (False, 0.002), (True, 100.0)])
def test_dag_weights_match_laplacian_and_tangent_construction(hole, cutoff):
    from depth_normals import DepthDerivative

    rng = np.random.default_rng(71)
    z = rng.uniform(1.5, 2.4, size=(7, 7))
    camera = Camera(10, 17, 2, 4, 1.3)
    if hole:
        z[3, 1] = np.nan
    tau = 0.5

    def roughness(v, u):
        neighbors = np.array([z[v, u - 1], z[v, u + 1], z[v - 1, u], z[v + 1, u]])
        return abs(neighbors.sum() - 4 * z[v, u]) if np.isfinite(neighbors).all() else np.inf

    def derivative(before, after):
        scores = np.array([roughness(*before), roughness(*after)])
        gradients = np.array([z[3, 3] - z[before], z[after] - z[3, 3]])
        if abs(scores[0] - scores[1]) > cutoff:
            return gradients[scores.argmin()]
        return np.average(gradients, weights=np.exp(-scores / tau))

    du = derivative((3, 2), (3, 4))
    dv = derivative((2, 3), (4, 3))
    rays = camera.rays(z.shape)
    tu = du * rays[3, 3] + z[3, 3] * (rays[3, 4] - rays[3, 3])
    tv = dv * rays[3, 3] + z[3, 3] * (rays[4, 3] - rays[3, 3])
    expected = np.cross(tu, tv)
    expected *= -np.sign(expected @ rays[3, 3]) / np.linalg.norm(expected)
    result = estimate(z, camera, DepthDerivative(tau, cutoff))
    np.testing.assert_allclose(result.normals[3, 3], expected, atol=1e-13)


def test_dag_separates_large_laplacian_from_missing_support():
    from depth_normals import DepthDerivative

    y, x = np.indices((9, 9))
    depth = np.where((x + y) % 2, 0.05, 1.65)
    camera = Camera(10, 12, 4, 4, 2)
    base = estimate(depth, camera, DepthDerivative(0.1, 0.05))
    large = estimate(depth * 1e308, camera, DepthDerivative(1e307, 5e306))
    np.testing.assert_array_equal(large.status, base.status)
    np.testing.assert_allclose(large.normals, base.normals)
