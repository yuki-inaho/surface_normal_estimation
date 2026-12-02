"""A one-pixel oracle for the signed distances in the default DDM Jacobi sweep."""

import numpy as np

from depth_normals import Camera, ThreeFilters, estimate


def directional_curvature(prev, center, nxt):
    slope = min(abs((prev - nxt) / 2), abs(prev - center), abs(center - nxt))
    return abs(2 * center - prev - nxt) / (1 + slope**2) ** 1.5


def ddm_oracle(depth, base, y, x):
    """Evaluate the first sweep at an interior pixel with complete depth support."""
    around = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    cross = [(0, 0), (-1, 0), (0, -1), (0, 1), (1, 0)]

    def curvature(y, x):
        center = depth[y, x]
        horizontal = directional_curvature(depth[y, x - 1], center, depth[y, x + 1])
        vertical = directional_curvature(depth[y - 1, x], center, depth[y + 1, x])
        return (horizontal + vertical) / 2

    def anchor(y, x):
        candidates = [(y + dy, x + dx) for dy, dx in cross]
        return base[min(candidates, key=lambda p: curvature(*p))]

    def continuity(y, x):
        values = [depth[y + dy, x + dx] for dy, dx in around]
        nearer = np.count_nonzero(values < depth[y, x])
        farther = np.count_nonzero(values > depth[y, x])
        return 1 - abs(nearer - farther) / (nearer + farther) if nearer + farther else 1.0

    center = anchor(y, x)
    adjacent = np.array([anchor(y + dy, x + dx) for dy, dx in around])
    weights = np.array([continuity(y + dy, x + dx) for dy, dx in around])
    candidates = np.vstack([center, adjacent])
    node_cost = np.linalg.norm(candidates - center, axis=1)
    edge_cost = np.linalg.norm(candidates[:, None] - adjacent, axis=2) @ weights
    return candidates[np.argmin(node_cost + curvature(y, x) * edge_cost)]


def test_ddm_uses_viewing_ray_oriented_normals_before_candidate_selection():
    rng = np.random.default_rng(914)
    depth = rng.uniform(1.0, 4.0, size=(11, 14)).astype(np.float32).astype(np.float64)
    camera = Camera(8, 8, 0.5, 1.0)
    base = estimate(depth, camera, ThreeFilters()).normals
    rays = camera.rays(depth.shape)
    assert np.any(base[2:-2, 2:-2, 2] > 0)  # An off-axis camera distinguishes ray from z.
    ddm = estimate(depth, camera, ThreeFilters("3f2n+ddm"))
    for y in range(3, depth.shape[0] - 3):
        for x in range(3, depth.shape[1] - 3):
            expected = ddm_oracle(depth, base, y, x)
            if np.dot(expected, rays[y, x]) > 0:
                expected = -expected
            np.testing.assert_allclose(ddm.normals[y, x], expected, atol=1e-7, rtol=0)


def test_ddm_parameters_control_neighbour_selection_and_sweeps():
    from depth_normals.demo import noisy_step

    scene = noisy_step((48, 64))
    anchor = estimate(scene.depth, scene.camera, "3f2n+")
    unary = estimate(scene.depth, scene.camera, ThreeFilters("3f2n+ddm", ddm_lambda=0.0))
    np.testing.assert_array_equal(unary.status, anchor.status)
    np.testing.assert_allclose(unary.normals, anchor.normals, rtol=0, atol=1e-7)

    # A stronger neighbourhood term changes the selected candidates on this fixture.
    def smooth(sweeps):
        return estimate(
            scene.depth,
            scene.camera,
            ThreeFilters("3f2n+ddm", ddm_sigma=0.01, ddm_lambda=10, ddm_iterations=sweeps),
        )

    first, second = smooth(1), smooth(2)
    valid = first.valid & second.valid & unary.valid
    assert np.any(np.linalg.norm(first.normals[valid] - unary.normals[valid], axis=-1) > 0.1)
    assert np.any(np.linalg.norm(second.normals[valid] - first.normals[valid], axis=-1) > 0.1)


def test_ddm_energy_minimizer_is_invariant_to_common_weight_scale():
    depth = np.random.default_rng(914).uniform(1, 4, size=(11, 14))
    camera = Camera(8, 8, 0.5, 1.0)
    expected = estimate(depth, camera, "3f2n+ddm")
    for weight in (2.0**-149, 2.0**127):
        method = ThreeFilters("3f2n+ddm", ddm_sigma=weight, ddm_lambda=weight)
        result = estimate(depth, camera, method)
        np.testing.assert_array_equal(result.normals, expected.normals)
