import numpy as np
import pytest

from depth_normals import Camera, RadiusPCA, Status, estimate
from depth_normals.synthetic import plane_scene, step_scene


def all_points(depth, camera, radius, sigma):
    """Independent search of every 3D point from every valid center."""
    rays = camera.rays(depth.shape)
    points = (rays * depth[..., None]).reshape(-1, 3)
    result = np.full((*depth.shape, 3), np.nan)
    support = np.zeros(depth.shape, dtype=np.uint64)
    planarity = np.full(depth.shape, np.nan)
    valid = np.isfinite(depth) & (depth > 0)
    observed = points[valid.ravel()]
    for v, u in zip(*np.nonzero(valid), strict=True):
        d = observed - points[v * depth.shape[1] + u]
        difference = d[np.sum(d * d, axis=-1) <= radius**2]
        support[v, u] = len(difference)
        if len(difference) < 3:
            continue
        weights = np.ones(len(difference))
        if sigma is not None:
            weights = np.exp(-0.5 * (difference[:, 2] / sigma) ** 2)
        residual = difference - np.average(difference, weights=weights, axis=0)
        values, vectors = np.linalg.eigh((residual * weights[:, None]).T @ residual / weights.sum())
        if values[2] <= 0 or values[1] - values[0] <= 1e-6 * values[2]:
            continue
        normal = vectors[:, 0]
        result[v, u] = normal if normal @ rays[v, u] <= 0 else -normal
        planarity[v, u] = (values[1] - values[0]) / values[2]
    return result, support, planarity


@pytest.mark.parametrize("radius,sigma", [(0.19, None), (0.32, 0.07), (2.35, None)])
def test_radius_matches_unpruned_global_cloud(radius, sigma):
    camera = Camera(19, 24, 7, 5, 3.5)
    scene = step_scene((12, 16), camera=camera)
    depth = scene.depth.copy()
    depth[3:5, 7:9] = np.nan
    depth[10, 11] = 0
    normals, counts, planarity = all_points(depth, camera, radius, sigma)
    result = estimate(depth, camera, RadiusPCA(radius, sigma), threads=2)
    np.testing.assert_array_equal(result.support_count, counts)
    np.testing.assert_allclose(result.normals, normals, atol=1e-8)
    np.testing.assert_allclose(result.planarity, planarity, atol=1e-8)
    assert result.status[3, 7] == Status.INVALID_CENTER
    scalar = estimate(depth, camera, RadiusPCA(radius, sigma, kernel="scalar"))
    np.testing.assert_array_equal(result.status, scalar.status)
    np.testing.assert_array_equal(result.support_count, scalar.support_count)
    np.testing.assert_allclose(result.normals, scalar.normals, atol=1e-10)
    np.testing.assert_allclose(result.planarity, scalar.planarity, atol=1e-10)


def test_radius_line_is_degenerate_and_small_radius_has_no_support():
    scene = plane_scene((9, 13))
    mask = np.zeros(scene.depth.shape, dtype=bool)
    mask[4, :] = True
    line = estimate(scene.depth, scene.camera, RadiusPCA(10), mask=mask)
    assert (line.status[4] == Status.ILL_CONDITIONED).all()
    out = estimate(scene.depth, scene.camera, RadiusPCA(1e-4))
    assert (out.status == Status.INSUFFICIENT_SUPPORT).all()
    assert np.isnan(out.planarity).all()
    assert (out.support_count == 1).all()


@pytest.mark.parametrize("skew", [-31.0, 0.0, 24.0])
@pytest.mark.parametrize("radius", [0.24, 1.65])
def test_projected_rows_retain_all_metric_neighbors(skew, radius):
    camera = Camera(26.0, 18.0, -2.5, 14.75, skew)
    rng = np.random.default_rng(751)
    depth = rng.uniform(0.85, 2.45, size=(15, 23))
    depth[rng.random(depth.shape) < 0.12] = np.nan
    normals, counts, planarity = all_points(depth, camera, radius, None)
    rays = camera.rays(depth.shape)
    grazing = np.abs(np.sum(normals * rays, axis=-1)) < 1e-9
    for kernel in ("scalar", "auto"):
        out = estimate(depth, camera, RadiusPCA(radius, kernel=kernel))
        np.testing.assert_array_equal(out.support_count, counts)
        # At exactly grazing incidence the sign of a PCA axis is ambiguous.
        np.testing.assert_allclose(out.normals[~grazing], normals[~grazing], atol=1e-8)
        np.testing.assert_allclose(
            np.abs(np.sum(out.normals[grazing] * normals[grazing], axis=-1)), 1
        )
        assert np.all(np.sum(out.normals[out.valid] * rays[out.valid], axis=-1) <= 1e-12)
        np.testing.assert_allclose(out.planarity, planarity, atol=1e-8)


def test_projected_rows_include_closed_ball_boundary():
    camera = Camera(16, 16, 8, 8)
    for kernel in ("scalar", "auto"):
        result = estimate(np.ones((17, 17)), camera, RadiusPCA(5 / 16, kernel=kernel))
        y, x = np.ogrid[-8:9, -8:9]
        assert result.support_count[8, 8] == ((x * x + y * y) <= 25).sum()


@pytest.mark.parametrize("scale", [1e-170, 1e-90, 1e90, 1e170])
@pytest.mark.parametrize("kernel,sigma", [("scalar", None), ("auto", None), ("auto", 0.21)])
def test_metric_similarity_keeps_closed_ball_and_covariance(scale, kernel, sigma):
    camera = Camera(5, 7, 3, 3, 0.25)
    v, u = np.indices((7, 8))
    depth = 1 / (1 + 0.037 * u - 0.022 * v)
    depth[5, 2] = np.nan
    normals, counts, planarity = all_points(depth, camera, 0.47, sigma)
    mode = RadiusPCA(0.47 * scale, None if sigma is None else sigma * scale, kernel=kernel)
    out = estimate(depth * scale, camera, mode)
    np.testing.assert_array_equal(out.support_count, counts)
    np.testing.assert_allclose(out.normals, normals, atol=1e-11)
    np.testing.assert_allclose(out.planarity, planarity, atol=1e-11)


@pytest.mark.parametrize("kernel", ["scalar", "auto"])
def test_repeated_smallest_eigenvalue_rejects_oblique_line_at_small_gap(kernel):
    # An exactly collinear 3D support has infinitely many valid plane normals.
    camera = Camera(13.43, 14.12, 1.5, 2.8, 4.7)
    mask = np.eye(5, dtype=bool)
    result = estimate(
        np.ones((5, 5)), camera, RadiusPCA(100, min_gap=1e-12, kernel=kernel), mask=mask
    )
    np.testing.assert_array_equal(result.support_count[mask], 5)
    np.testing.assert_array_equal(result.status[mask], Status.ILL_CONDITIONED)
    assert np.isnan(result.normals[mask]).all()


def test_small_resolved_eigenvalue_gap_remains_valid():
    camera = Camera(13.43, 14.12, 1.5, 2.8, 4.7)
    depth = np.ones((5, 5))
    depth[2, 2] += 1e-5
    mask = np.eye(5, dtype=bool)
    p = (camera.rays(depth.shape) * depth[..., None])[mask]
    values, axes = np.linalg.eigh(np.cov(p.T, bias=True))
    gap = (values[1] - values[0]) / values[2]
    for threshold, valid in [(0.8 * gap, True), (1.2 * gap, False)]:
        out = estimate(depth, camera, RadiusPCA(100, min_gap=threshold), mask=mask)
        np.testing.assert_array_equal(out.valid[mask], valid)
        if valid:
            np.testing.assert_allclose(out.planarity[mask], gap, rtol=2e-6)
            np.testing.assert_allclose(np.abs(out.normals[mask] @ axes[:, 0]), 1, atol=1e-9)


def test_grazing_plane_has_a_valid_unoriented_axis():
    camera = Camera(9, 7, 4, 3)
    v, u = np.indices((7, 9))
    mask = v == 3
    depth = 1 + 0.03 * (u - 3) ** 2
    rays = camera.rays(depth.shape)
    for kernel in ("scalar", "auto"):
        out = estimate(depth, camera, RadiusPCA(10, kernel=kernel), mask=mask)
        assert np.all(out.valid[mask])
        np.testing.assert_allclose(np.abs(out.normals[mask, 1]), 1)
        np.testing.assert_allclose((out.normals[mask] * rays[mask]).sum(axis=1), 0, atol=1e-14)
