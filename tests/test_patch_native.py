"""Backend parity, native shape safety, and independent concurrent calls."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from depth_normals._patch import Camera, EstimatorConfig, NormalEstimator, estimate_normals

native = pytest.importorskip("depth_normals._native", reason="native extension must be built")


def _assert_same_result(expected, observed):
    np.testing.assert_array_equal(observed.status, expected.status)
    for attribute in (
        "normals",
        "gradients",
        "inverse_depth",
        "condition",
        "effective_samples",
        "residual_rms",
        "weight_sum",
    ):
        np.testing.assert_allclose(
            getattr(observed, attribute),
            getattr(expected, attribute),
            rtol=3e-10,
            atol=3e-12,
            equal_nan=True,
            err_msg=attribute,
        )


@pytest.mark.parametrize("kernel", ["direct", "optimized"])
@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_native_parity_for_arbitrary_weights_masks_and_skew(kernel, threads, adaptive):
    rng = np.random.default_rng(410)
    shape = (9, 11)
    inverse = rng.uniform(0.5, 0.8, shape)
    depth = 1 / inverse
    depth[2, 4] = np.nan
    depth[4, 6] = 0
    mask = rng.random(shape) > 0.07
    confidence = rng.uniform(0.1, 1, shape)
    confidence[5, 7] = 0
    offsets = np.array([(0, 0), (-2, -1), (-1, 2), (0, -2), (2, 0), (1, 1), (-1, 0), (0, 1)])
    spatial = rng.uniform(0.1, 1, len(offsets))
    pairs = rng.uniform(0.2, 1, (*shape, len(offsets)))
    config = EstimatorConfig(
        range_sigma=0.2 if adaptive else None, path_sigma=0.2 if adaptive else None, path_tau=0.8
    )
    camera = Camera(120, 110, 4.6, 3.8, skew=17)
    arguments = dict(
        config=config,
        mask=mask,
        confidence=confidence,
        offsets=offsets,
        spatial_weights=spatial,
        pair_weights=pairs,
    )
    expected = estimate_normals(depth, camera, backend="numpy", **arguments)
    observed = estimate_normals(
        depth, camera, backend="native", kernel=kernel, threads=threads, **arguments
    )
    _assert_same_result(expected, observed)


def test_reusable_estimator_can_be_called_concurrently_without_shared_buffers():
    rng = np.random.default_rng(411)
    camera = Camera(100, 100, 4, 3)
    estimator = NormalEstimator(camera, EstimatorConfig(path_sigma=0.1), threads=2)
    depth_maps = [rng.uniform(1.2, 2.0, (7, 9)) for _ in range(4)]
    expected = [estimator.estimate(depth) for depth in depth_maps]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(estimator.estimate, depth_maps))
    for reference, result, depth in zip(expected, actual, depth_maps):
        _assert_same_result(reference, result)
        assert not np.shares_memory(result.normals, depth)
    assert not np.shares_memory(actual[0].normals, actual[1].normals)


def _native_arguments():
    shape = (3, 4)
    offsets = np.array([(u, v) for v in range(-1, 2) for u in range(-1, 2)], dtype=np.int32)
    return [
        np.ones(shape),
        np.ones(shape),
        np.ones(shape, dtype=np.uint8),
        offsets,
        np.ones(len(offsets)),
        np.empty((0, 0, 0)),
        40.0,
        40.0,
        1.5,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1e-8,
        1,
        "optimized",
        np.full((*shape, 10), np.nan),
        np.empty(shape, dtype=np.uint8),
    ]


@pytest.mark.parametrize(
    "index,replacement",
    [
        (1, np.ones((2, 4))),
        (2, np.ones((3, 3), dtype=np.uint8)),
        (3, np.zeros((9, 3), dtype=np.int32)),
        (4, np.ones(8)),
        (5, np.ones((3, 4, 8))),
        (17, np.ones((3, 4, 9))),
        (18, np.ones((3, 3), dtype=np.uint8)),
    ],
)
def test_native_boundary_rejects_incompatible_shapes(index, replacement):
    arguments = _native_arguments()
    arguments[index] = replacement
    with pytest.raises((ValueError, TypeError)):
        native.compute(*arguments)


def test_native_build_information_is_observed_not_assumed():
    info = native.build_info()
    assert isinstance(info, dict)
    assert "compiler" in info and "openmp" in info


@pytest.mark.parametrize("restrict_mask", [False, True])
def test_native_depth_preparation_matches_explicit_inverse_and_unit_confidence(restrict_mask):
    arguments = _native_arguments()
    depth = np.array(
        [[0.0, np.nan, np.inf, -1.0], [1.0, 0.5, 2.0, 3.0], [np.nextafter(0.0, 1.0), 1.0, 0.5, 2.0]]
    )
    mask = np.ones(depth.shape, dtype=np.uint8)
    if restrict_mask:
        mask[1, 2] = 0
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        inverse = 1 / depth
    valid = (mask != 0) & np.isfinite(inverse) & (inverse > 0) & (depth > 0)
    arguments[:3] = [np.where(valid, inverse, 0), np.ones(depth.shape), valid.astype(np.uint8)]
    native.compute(*arguments)
    diagnostics, status = (array.copy() for array in arguments[-2:])
    arguments[:3] = [
        depth,
        np.empty((0, 0)),
        mask if restrict_mask else np.empty((0, 0), dtype=np.uint8),
    ]
    native.compute(*arguments, input_is_depth=True)
    np.testing.assert_array_equal(arguments[-1], status)
    np.testing.assert_array_equal(arguments[-2], diagnostics)
