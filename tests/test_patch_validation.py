"""Failure statuses and rejection of ambiguous or unsafe public inputs."""

import warnings

import numpy as np
import pytest

from depth_normals._patch import Camera, EstimatorConfig, NormalEstimator, estimate_normals
from depth_normals.models import Status
from depth_normals.synthetic import corrupt_scene, plane_scene, sphere_scene, step_scene


@pytest.mark.parametrize("bad_depth", [[], np.empty((0, 3)), np.ones(4), np.ones((2, 2, 1))])
def test_depth_requires_a_nonempty_two_dimensional_array(bad_depth):
    with pytest.raises(ValueError):
        estimate_normals(bad_depth, Camera(40, 40, 1, 1), backend="numpy")


@pytest.mark.parametrize(
    "bad_depth", [np.ones((3, 3), dtype=complex), np.ones((3, 3), dtype=bool), [["1", "2"]]]
)
def test_depth_rejects_nonreal_or_implicit_text_inputs(bad_depth):
    with pytest.raises(TypeError):
        estimate_normals(bad_depth, Camera(40, 40, 1, 1), backend="numpy")


@pytest.mark.parametrize(
    "intrinsics", [(-1, 40, 0, 0), (40, 0, 0, 0), (np.inf, 40, 0, 0), (40, 40, np.nan, 0)]
)
def test_camera_rejects_invalid_intrinsics(intrinsics):
    with pytest.raises(ValueError):
        Camera(*intrinsics)


@pytest.mark.parametrize(
    "arguments",
    [
        {"radius": 0},
        {"radius": 1.5},
        {"radius": True},
        {"spatial_sigma": 0},
        {"range_sigma": -1},
        {"path_sigma": np.nan},
        {"path_tau": 0},
        {"min_eigen_ratio": -0.1},
        {"min_eigen_ratio": 1},
    ],
)
def test_config_rejects_undefined_parameter_values(arguments):
    with pytest.raises((TypeError, ValueError)):
        EstimatorConfig(**arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"offsets": [(0, 0), (0, 0)]},
        {"offsets": [[0.5, 1.0]]},
        {"offsets": []},
        {"offsets": [[2**40, 0]]},
        {"offsets": [(0, 0), (1, 0)], "spatial_weights": [1]},
        {"offsets": [(0, 0), (1, 0)], "spatial_weights": [1, -1]},
        {"backend": "automatic"},
        {"threads": 0},
        {"threads": 1.5},
        {"threads": True},
        {"kernel": "fast-math"},
    ],
)
def test_estimator_rejects_ambiguous_stencils_and_execution_options(arguments):
    options = {"backend": "numpy", **arguments}
    with pytest.raises((TypeError, ValueError)):
        NormalEstimator(Camera(40, 40, 1, 1), **options)


@pytest.mark.parametrize(
    "argument,value",
    [
        ("confidence", np.full((4, 4), -1.0)),
        ("confidence", np.full((4, 4), np.nan)),
        ("confidence", np.full((4, 4), np.inf)),
        ("confidence", np.ones((3, 4))),
        ("pair_weights", np.ones((4, 4, 24))),
        ("pair_weights", np.full((4, 4, 25), -1.0)),
    ],
)
def test_observation_masks_and_weights_are_validated(argument, value):
    with pytest.raises((TypeError, ValueError)):
        estimate_normals(
            np.ones((4, 4)), Camera(40, 40, 1, 1), backend="numpy", **{argument: value}
        )


@pytest.mark.parametrize(
    "mask,error",
    [(np.ones((4, 4)), TypeError), (np.ones((3, 4), dtype=bool), ValueError)],
)
def test_mask_errors_distinguish_type_and_shape(mask, error):
    with pytest.raises(error, match="mask"):
        estimate_normals(np.ones((4, 4)), Camera(40, 40, 1, 1), backend="numpy", mask=mask)


def test_nonfinite_zero_negative_and_inverse_overflow_depth_are_invalid_centres():
    depth = np.ones((7, 8))
    invalid = [np.nan, np.inf, -np.inf, 0.0, -1.0, np.nextafter(0.0, 1.0)]
    depth[3, 1:7] = invalid
    result = estimate_normals(depth, Camera(40, 40, 3, 3), backend="numpy")
    np.testing.assert_array_equal(result.status[3, 1:7], Status.INVALID_CENTER)
    assert np.isnan(result.normals[3, 1:7]).all()
    assert np.isnan(result.gradients[3, 1:7]).all()
    assert np.isnan(result.inverse_depth[3, 1:7]).all()


def test_zero_confidence_disables_observations_but_does_not_invalidate_centres():
    depth = np.ones((5, 5))
    confidence = np.ones((5, 5))
    confidence[2, 2] = 0
    result = estimate_normals(depth, Camera(40, 40, 2, 2), confidence=confidence, backend="numpy")
    assert result.status[2, 2] == Status.OK
    empty = estimate_normals(
        depth, Camera(40, 40, 2, 2), confidence=np.zeros((5, 5)), backend="numpy"
    )
    assert np.all(empty.status == Status.INSUFFICIENT_SUPPORT)
    assert np.isnan(empty.normals).all()


def test_stencil_input_is_snapshotted_and_noncontiguous_images_are_supported():
    offsets = np.array([(u, v) for v in range(-1, 2) for u in range(-1, 2)])
    weights = np.ones(9)
    estimator = NormalEstimator(
        Camera(40, 40, 2, 2), offsets=offsets, spatial_weights=weights, backend="numpy"
    )
    offsets[:] = 100
    weights[:] = 0
    source = np.ones((10, 10))
    depth = source[::2, ::2]
    result = estimator.estimate(depth)
    assert result.valid.all()
    assert not np.shares_memory(source, result.normals)
    np.testing.assert_array_equal(source, 1)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_extreme_finite_depths_never_produce_valid_nonfinite_normals(backend):
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    depth = np.full((5, 5), 1e-300)
    depth[1, 1] = 2e-300
    depth[2, 3] = 1e300
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        result = estimate_normals(depth, Camera(40, 40, 2, 2), backend=backend)
    assert not [warning for warning in caught if issubclass(warning.category, RuntimeWarning)]
    assert np.isfinite(result.normals[result.valid]).all()
    assert np.isnan(result.normals[~result.valid]).all()
    if result.valid.any():
        np.testing.assert_allclose(
            np.linalg.norm(result.normals[result.valid], axis=-1), 1, atol=1e-12
        )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_finite_normal_components_with_overflowing_length_are_not_accepted_as_zero(backend):
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    v, u = np.indices((5, 5))
    depth = 1 / (10.0 + 1.5 * u + 1.5 * v)
    result = estimate_normals(depth, Camera(1e308, 1e308, 2, 2), backend=backend)
    if result.valid[2, 2]:
        normal = result.normals[2, 2]
        assert np.isfinite(normal).all()
        assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-13)
        np.testing.assert_allclose(normal[:2], -np.ones(2) / np.sqrt(2), atol=2e-13)
    else:
        assert result.status[2, 2] == Status.NUMERICAL_FAILURE
        assert np.isnan(result.normals[2, 2]).all()


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_tiny_range_and_path_scales_preserve_zero_differences(backend):
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    result = estimate_normals(
        np.full((5, 5), 2.0),
        Camera(40, 40, 2, 2),
        backend=backend,
        config=EstimatorConfig(range_sigma=1e-300, path_sigma=1e-300),
    )
    assert result.valid.all(), "Zero differences have zero cost even for tiny positive sigma."
    np.testing.assert_allclose(result.normals, np.broadcast_to([0, 0, -1], (5, 5, 3)), atol=1e-13)


@pytest.mark.parametrize(
    "factory,arguments",
    [
        (plane_scene, {"normal": (0, 0, 0)}),
        (plane_scene, {"distance": -1}),
        (plane_scene, {"shape": (0, 5)}),
        (step_scene, {"near_depth": 4, "far_depth": 2}),
        (step_scene, {"split_column": 0}),
        (sphere_scene, {"radius": 0}),
        (sphere_scene, {"center": (0, 0, 0.5), "radius": 1}),
    ],
)
def test_synthetic_parameters_have_explicit_domains(factory, arguments):
    with pytest.raises((TypeError, ValueError)):
        factory(**arguments)


def test_corruption_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        corrupt_scene(plane_scene((4, 5)), missing_fraction=1.1)
