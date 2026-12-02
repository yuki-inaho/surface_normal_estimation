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
