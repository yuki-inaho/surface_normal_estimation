"""Independent analytic geometry and population-aware accuracy checks."""

import numpy as np
import pytest

from depth_normals._patch import Camera, estimate_normals
from depth_normals.metrics import angular_error_degrees, prediction_metrics
from depth_normals.synthetic import corrupt_scene, plane_scene, sphere_scene, step_scene


@pytest.mark.parametrize("skew", [-35.0, 0.0, 22.0])
def test_calibrated_rays_and_planar_normals(skew):
    shape = (11, 13)
    camera = Camera(70, 60, 5.2, 4.7, skew=skew)
    scene = plane_scene(shape, camera=camera, normal=(-0.4, 0.3, -1.0), distance=2.0)
    v, u = np.indices(shape)
    pixels = np.stack((u, v, np.ones(shape)), axis=-1)
    rays = np.linalg.solve(camera.matrix, pixels.reshape(-1, 3).T).T.reshape(*shape, 3)
    np.testing.assert_allclose(camera.rays(shape), rays, rtol=1e-14, atol=1e-14)
    points = scene.depth[..., None] * rays
    direction = np.array(scene.metadata["normal"])
    np.testing.assert_allclose(points @ direction, -2.0, atol=2e-14)
    result = estimate_normals(scene.depth, camera, backend="numpy")
    assert result.valid.all(), "Clipped image-border patches still contain noncollinear points."
    assert np.max(angular_error_degrees(result.normals, scene.truth_normals)) < 3e-10
    np.testing.assert_allclose(result.inverse_depth, 1 / scene.depth, rtol=1e-12, atol=1e-14)
    assert np.all(np.einsum("...i,...i->...", result.normals, rays) < 0)


def test_sphere_truth_comes_from_the_sphere_equation():
    camera = Camera(45, 42, 23.1, 17.3, skew=4.5)
    center = np.array([0.04, -0.05, 3.0])
    scene = sphere_scene((36, 48), camera=camera, center=tuple(center), radius=0.8)
    assert 0 < scene.truth_valid.sum() < scene.truth_valid.size
    points = (
        scene.depth[scene.truth_valid, None] * camera.rays(scene.depth.shape)[scene.truth_valid]
    )
    radial = points - center
    np.testing.assert_allclose(np.linalg.norm(radial, axis=-1), 0.8, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(scene.truth_normals[scene.truth_valid], radial / 0.8, atol=1e-13)
    assert np.all(np.sum(scene.truth_normals[scene.truth_valid] * points, axis=-1) < 0)
    assert np.isnan(scene.depth[~scene.truth_valid]).all()
    assert scene.boundary_mask.any() and np.all(~scene.boundary_mask | scene.truth_valid)


def test_corruption_retains_truth_and_is_reproducible():
    clean = step_scene((14, 18), boundary_width=2)
    first = corrupt_scene(clean, noise_sigma=0.01, missing_fraction=0.2, seed=873)
    second = corrupt_scene(clean, noise_sigma=0.01, missing_fraction=0.2, seed=873)
    np.testing.assert_array_equal(first.depth, second.depth)
    np.testing.assert_array_equal(first.truth_normals, clean.truth_normals)
    np.testing.assert_array_equal(first.truth_valid, clean.truth_valid)
    np.testing.assert_array_equal(first.boundary_mask, clean.boundary_mask)
    assert np.isnan(first.depth).any()
    assert np.isfinite(clean.depth).all(), "Corruption must not mutate the source scene."
    missing = corrupt_scene(clean, missing_fraction=1.0)
    assert np.isnan(missing.depth).all() and missing.truth_valid.all()


def test_angles_are_oriented_and_accurate_near_zero():
    radians = 1e-10
    truth = np.array([[[0.0, 0.0, -1.0]] * 4])
    estimate = np.array(
        [
            [
                [0.0, 0.0, -1e300],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [np.sin(radians), 0.0, -np.cos(radians)],
            ]
        ]
    )
    errors = angular_error_degrees(estimate, truth)
    np.testing.assert_allclose(errors[0, :3], [0, 90, 180], atol=1e-13)
    assert errors[0, 3] == pytest.approx(np.degrees(radians), rel=1e-12)
    estimate[0, 0] = 0
    assert np.isnan(angular_error_degrees(estimate, truth)[0, 0])


def test_metrics_report_coverage_separately_from_common_errors():
    truth = np.zeros((2, 3, 3))
    truth[..., 2] = -1
    estimate = truth.copy()
    estimate[0, 0] = np.nan
    estimate[1, 2] = [1, 0, 0]
    truth_valid = np.ones((2, 3), dtype=bool)
    truth_valid[0, 2] = False
    boundary = np.zeros((2, 3), dtype=bool)
    boundary[:, 0] = True
    common = np.zeros((2, 3), dtype=bool)
    common[1, 0:2] = True
    report = prediction_metrics(
        estimate, truth, truth_valid=truth_valid, boundary_mask=boundary, common_valid=common
    )
    assert report["truth_count"] == 5 and report["prediction_count"] == 4
    assert report["missing_count"] == 1 and report["coverage"] == 0.8
    assert report["individual"]["all"]["mean"] == 22.5
    assert report["common"]["all"]["count"] == 2
    assert report["common"]["all"]["mean"] == 0
    assert report["regions"]["boundary"]["coverage"] == 0.5
    common[0, 0] = True
    with pytest.raises(ValueError, match="common_valid"):
        prediction_metrics(estimate, truth, common_valid=common)


def test_empty_evaluation_populations_do_not_create_nan_json_values():
    truth = np.full((2, 2, 3), np.nan)
    result = prediction_metrics(truth, truth)
    assert result["coverage"] is None and result["common"] is None
    assert result["individual"]["all"] == {
        "count": 0,
        "mean": None,
        "median": None,
        "p95": None,
        "rmse": None,
        "max": None,
    }
