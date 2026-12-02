"""Direct matrix and exhaustive-path oracles, independent of implementation formulas."""

from itertools import product

import numpy as np
import pytest

from depth_normals._patch import Camera, EstimatorConfig, estimate_normals
from depth_normals.models import Status
from depth_normals.synthetic import plane_scene


def _direct_weighted_fit(depth, camera, center, offsets, weights):
    """Solve the full three-column design matrix; do not use moment elimination."""
    v, u = center
    positions, observations, accepted_weights = [], [], []
    for (du, dv), weight in zip(offsets, weights):
        qv, qu = v + int(dv), u + int(du)
        if 0 <= qv < depth.shape[0] and 0 <= qu < depth.shape[1] and weight > 0:
            z = depth[qv, qu]
            if np.isfinite(z) and z > 0:
                positions.append((1.0, du, dv))
                observations.append(1.0 / z)
                accepted_weights.append(weight)
    design = np.asarray(positions, dtype=float)
    roots = np.sqrt(accepted_weights)
    coefficients = np.linalg.lstsq(
        design * roots[:, None], np.asarray(observations) * roots, rcond=None
    )[0]
    # Obtain the normal from three 3-D points on the fitted plane, independently
    # of the estimator's closed-form K-transpose normal conversion.
    locations = np.array([[u, v, 1], [u + 1, v, 1], [u, v + 1, 1]], dtype=float)
    inverse_depths = coefficients[0] + np.array([0, coefficients[1], coefficients[2]])
    points = np.linalg.solve(camera.matrix, locations.T).T / inverse_depths[:, None]
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    normal /= np.linalg.norm(normal)
    if normal @ points[0] > 0:
        normal = -normal
    return coefficients, normal


def test_arbitrary_pair_weights_and_irregular_offsets_match_full_design_matrix():
    rng = np.random.default_rng(301)
    shape = (9, 10)
    v, u = np.indices(shape)
    depth = 1 / (0.6 + 0.01 * u - 0.005 * v + rng.normal(0, 0.004, shape))
    offsets = np.array([(0, 0), (1, 0), (0, 1), (-2, 0), (2, 1), (0, -2), (-1, 2), (1, -1)])
    spatial = np.array([1.0, 0.3, 0.8, 0.5, 0.15, 0.7, 0.25, 0.9])
    confidence = rng.uniform(0.2, 2, shape)
    pairs = rng.uniform(0.2, 1.5, (*shape, len(offsets)))
    camera = Camera(100, 95, 4.2, 3.9, skew=18)
    sigma = 0.03
    result = estimate_normals(
        depth,
        camera,
        backend="numpy",
        offsets=offsets,
        spatial_weights=spatial,
        confidence=confidence,
        pair_weights=pairs,
        config=EstimatorConfig(range_sigma=sigma),
    )
    for center in [(3, 3), (4, 5), (5, 4), (6, 6)]:
        row, column = center
        weights = []
        for index, (du, dv) in enumerate(offsets):
            qv, qu = row + dv, column + du
            delta = 1 / depth[qv, qu] - 1 / depth[center]
            weights.append(
                spatial[index]
                * confidence[qv, qu]
                * pairs[row, column, index]
                * np.exp(-0.5 * (delta / sigma) ** 2)
            )
        beta, normal = _direct_weighted_fit(depth, camera, center, offsets, weights)
        assert result.valid[center]
        np.testing.assert_allclose(result.inverse_depth[center], beta[0], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(result.gradients[center], beta[1:], rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(result.normals[center], normal, atol=2e-12)


def test_one_sided_missing_observations_reproduce_the_plane():
    scene = plane_scene((11, 13), normal=(0.2, -0.1, -1.0))
    mask = np.zeros(scene.depth.shape, dtype=bool)
    mask[3:9, 6:11] = True
    mask[4, 7] = False
    mask[6, 8] = False
    result = estimate_normals(scene.depth, scene.camera, mask=mask, backend="numpy")
    assert result.valid[5, 6]
    np.testing.assert_allclose(result.normals[5, 6], scene.truth_normals[5, 6], atol=3e-12)
    assert result.status[5, 5] == Status.INVALID_CENTER


def test_common_scaling_of_all_weight_inputs_does_not_change_the_estimate():
    rng = np.random.default_rng(302)
    scene = plane_scene((7, 9))
    offsets = np.array(list(product(range(-1, 2), repeat=2)), dtype=np.int32)
    spatial = rng.uniform(0.1, 1, len(offsets))
    confidence = rng.uniform(0.1, 1, scene.depth.shape)
    pairs = rng.uniform(0.1, 1, (*scene.depth.shape, len(offsets)))
    arguments = dict(backend="numpy", offsets=offsets)
    first = estimate_normals(
        scene.depth,
        scene.camera,
        spatial_weights=spatial,
        confidence=confidence,
        pair_weights=pairs,
        **arguments,
    )
    second = estimate_normals(
        scene.depth,
        scene.camera,
        spatial_weights=spatial * 1e180,
        confidence=confidence * 1e120,
        pair_weights=pairs * 1e80,
        **arguments,
    )
    np.testing.assert_array_equal(first.status, second.status)
    np.testing.assert_allclose(first.normals, second.normals, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(first.gradients, second.gradients, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(first.effective_samples, second.effective_samples, rtol=1e-12)


def test_rank_deficiency_insufficient_support_and_nonpositive_fit_are_distinct():
    depth = np.ones((7, 7))
    camera = Camera(40, 40, 3, 3)
    line = np.array([(i, 0) for i in range(-2, 3)])
    result = estimate_normals(depth, camera, offsets=line, backend="numpy")
    assert result.status[3, 3] == Status.ILL_CONDITIONED
    short = estimate_normals(depth, camera, offsets=[(0, 0), (1, 0)], backend="numpy")
    assert short.status[3, 3] == Status.INSUFFICIENT_SUPPORT
    offsets = np.array([(1, 0), (2, 0), (1, 1)])
    depth[3, 4] = 10
    depth[3, 5] = 1 / 0.3
    depth[4, 4] = 10
    negative = estimate_normals(depth, camera, offsets=offsets, backend="numpy")
    assert negative.status[3, 3] == Status.NONPOSITIVE_FIT
    for output in [result, short, negative]:
        assert np.isnan(output.normals[3, 3]).all()
        assert np.isnan(output.gradients[3, 3]).all()
        assert np.isnan(output.inverse_depth[3, 3])


def _enumerate_path_costs(rho, valid, center, offset, sigma):
    """Enumerate every monotone path; intentionally perform no DP memoization."""
    cv, cu = center
    du, dv = (int(x) for x in offset)
    target = (cv + dv, cu + du)
    if not valid[center]:
        return []
    costs = []

    def walk(v, u, remaining_u, remaining_v, accumulated):
        if remaining_u == 0 and remaining_v == 0:
            costs.append(accumulated)
            return
        for step_u, step_v in ((np.sign(du), 0), (0, np.sign(dv))):
            if step_u and remaining_u > 0 or step_v and remaining_v > 0:
                qv, qu = v + int(step_v), u + int(step_u)
                if 0 <= qv < rho.shape[0] and 0 <= qu < rho.shape[1] and valid[qv, qu]:
                    cost = ((rho[qv, qu] - rho[v, u]) / sigma) ** 2
                    walk(
                        qv,
                        qu,
                        remaining_u - bool(step_u),
                        remaining_v - bool(step_v),
                        accumulated + cost,
                    )

    if 0 <= target[0] < rho.shape[0] and 0 <= target[1] < rho.shape[1]:
        walk(cv, cu, abs(du), abs(dv), 0.0)
    return costs


@pytest.mark.parametrize("radius", [2, 3])
def test_path_weights_match_exhaustive_monotone_path_enumeration(radius):
    rng = np.random.default_rng(303)
    shape = (5, 6)
    rho = rng.uniform(0.6, 1.0, shape)
    depth = 1 / rho
    depth[2, 2] = np.nan
    mask = np.ones(shape, dtype=bool)
    mask[1, 1] = False
    confidence = np.ones(shape)
    confidence[2, 3] = 0
    valid = np.isfinite(depth) & mask
    offsets = np.array(
        [(du, dv) for dv in range(-radius, radius + 1) for du in range(-radius, radius + 1)],
        dtype=np.int32,
    )
    sigma, tau = 0.2, 0.7
    path_weights = np.zeros((*shape, len(offsets)))
    for center in np.ndindex(shape):
        for index, offset in enumerate(offsets):
            candidates = _enumerate_path_costs(rho, valid, center, offset, sigma)
            if candidates:
                path_weights[center[0], center[1], index] = np.exp(-min(candidates) / tau)
    camera = Camera(40, 43, 2.5, 2, skew=3)
    path_result = estimate_normals(
        depth,
        camera,
        mask=mask,
        confidence=confidence,
        backend="numpy",
        config=EstimatorConfig(radius=radius, spatial_sigma=None, path_sigma=sigma, path_tau=tau),
    )
    explicit_result = estimate_normals(
        depth,
        camera,
        mask=mask,
        confidence=confidence,
        backend="numpy",
        offsets=offsets,
        pair_weights=path_weights,
        config=EstimatorConfig(radius=radius, spatial_sigma=None),
    )
    np.testing.assert_array_equal(path_result.status, explicit_result.status)
    np.testing.assert_allclose(
        path_result.normals, explicit_result.normals, atol=3e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        path_result.gradients, explicit_result.gradients, atol=3e-13, equal_nan=True
    )
    assert path_result.status[2, 3] != Status.INVALID_CENTER, (
        "Zero confidence does not block a path."
    )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_path_weight_matches_theoretical_one_sigma_barrier(backend):
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    # Every path from the centre to the right column crosses one inverse-depth
    # jump of one sigma. Its cost is 1, so tau=0.5 assigns weight exp(-2).
    depth = np.array([[1.0, 1.0, 2.0]] * 3)
    config = EstimatorConfig(radius=1, spatial_sigma=None, path_sigma=0.5, path_tau=0.5)
    result = estimate_normals(depth, Camera(40, 40, 1, 1), config=config, backend=backend)
    assert result.valid[1, 1]
    np.testing.assert_allclose(result.weight_sum[1, 1], 6 + 3 * np.exp(-2), rtol=1e-14)


@pytest.fixture(params=[("numpy", "direct"), ("native", "direct"), ("native", "optimized")])
def implementation(request):
    backend, kernel = request.param
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    return {"backend": backend, "kernel": kernel}


@pytest.mark.parametrize("exclude_center", ["confidence", "offsets"])
def test_free_intercept_ignores_an_excluded_extreme_center(implementation, exclude_center):
    # A valid center selects the output pixel, but has no influence on this fit.
    # Referencing its 1e24 inverse depth would erase all variations in the actual plane.
    v, u = np.indices((5, 5))
    depth = 1 / (1.0 + 0.125 * (u - 2) - 0.0625 * (v - 2))
    depth[2, 2] = 1e-24
    if exclude_center == "confidence":
        confidence = np.ones_like(depth)
        confidence[2, 2] = 0
        weights = {"confidence": confidence}
    else:
        weights = {"offsets": [(x, y) for x, y in product((-1, 0, 1), repeat=2) if x or y]}
    result = estimate_normals(
        depth,
        Camera(8, 8, 2, 2),
        config=EstimatorConfig(radius=1, spatial_sigma=None),
        **implementation,
        **weights,
    )
    assert result.valid[2, 2]
    assert result.inverse_depth[2, 2] == pytest.approx(1, abs=1e-14)
    np.testing.assert_allclose(result.gradients[2, 2], (0.125, -0.0625), atol=1e-14, rtol=0)
    assert result.residual_rms[2, 2] < 1e-14


@pytest.mark.parametrize(
    "sigma,tau,exponent",
    [(2.0**-512, 2.0**1022, 4.0), (2.0**538, 2.0**-1074, 0.25)],
)
def test_path_weights_keep_representable_exponents(implementation, sigma, tau, exponent):
    # The raw squared cost respectively overflows or underflows, but D/tau is finite.
    depth = np.array([[1.0, 1.0, 0.5]] * 3)
    result = estimate_normals(
        depth,
        Camera(8, 8, 1, 1),
        **implementation,
        config=EstimatorConfig(radius=1, spatial_sigma=None, path_sigma=sigma, path_tau=tau),
    )
    assert result.valid[1, 1]
    np.testing.assert_allclose(result.weight_sum[1, 1], 6 + 3 * np.exp(-exponent), rtol=1e-14)


def test_wls_downweighted_outlier_is_invariant_to_stencil_order(implementation):
    v, u = np.indices((5, 5))
    depth = 1 / (1 + 0.125 * (u - 2) - 0.0625 * (v - 2))
    depth[2, 2] = 1e-24
    confidence = np.ones_like(depth)
    confidence[2, 2] = 1e-60
    # First and last positions are a deliberately bad choice of numerical pivot.
    offsets = [(0, 0)] + [(x, y) for x, y in product((-1, 0, 1), repeat=2) if x or y]
    for stencil in (offsets, offsets[::-1]):
        result = estimate_normals(
            depth,
            Camera(8, 8, 2, 2),
            offsets=stencil,
            spatial_weights=np.ones(9),
            confidence=confidence,
            **implementation,
        )
        assert result.valid[2, 2]
        assert result.inverse_depth[2, 2] == pytest.approx(1, abs=1e-14)
        np.testing.assert_allclose(result.gradients[2, 2], (0.125, -0.0625), atol=1e-14, rtol=0)
        np.testing.assert_allclose(result.residual_rms[2, 2], 1e-6 / np.sqrt(8), rtol=1e-12)
