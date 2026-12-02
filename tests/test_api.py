from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from depth_normals import Camera, Estimator, EstimatorConfig, Status, WeightedPatch, estimate
from depth_normals.synthetic import plane_scene


def test_metres_millimetres_mask_and_missing_sentinel():
    camera = Camera(50, 51, 6, 5)
    raw = np.full((11, 13), 1600, dtype=np.uint16)
    raw[3, 4] = 65535
    raw[6, 8] = 0
    mask = np.ones(raw.shape, dtype=bool)
    mask[5, 7] = False
    metres = raw / 1000
    metres[3, 4] = np.nan
    reference = estimate(metres, camera, mask=mask)
    result = Estimator(camera, WeightedPatch()).estimate(raw, unit="mm", mask=mask)
    np.testing.assert_array_equal(result.status, reference.status)
    np.testing.assert_allclose(result.normals, reference.normals)
    assert (
        result.status[3, 4] == result.status[6, 8] == result.status[5, 7] == Status.INVALID_CENTER
    )
    assert result.patch is not None
    assert result.planarity is None
    np.testing.assert_array_equal(raw[3, 4], 65535)


def test_camera_facing_analytic_tilt_and_view_inputs():
    scene = plane_scene((19, 25))
    depth = np.asfortranarray(scene.depth)
    depth.flags.writeable = False
    result = estimate(depth, scene.camera)
    assert result.valid.all()
    np.testing.assert_allclose(result.normals, scene.truth_normals, atol=1e-10)


def test_reject_unknown_units_masks_and_threads():
    camera = Camera(50, 51, 6, 5)
    depth = np.ones((11, 13))
    with pytest.raises(ValueError, match="unit"):
        estimate(depth, camera, unit="cm")
    with pytest.raises(TypeError, match="bool"):
        estimate(depth, camera, mask=depth)
    with pytest.raises(ValueError, match="shape"):
        estimate(depth, camera, mask=np.ones((4, 4), dtype=bool))
    with pytest.raises(ValueError, match="threads"):
        Estimator(camera, WeightedPatch(), threads=0)


def test_thread_bounds_match_public_and_patch_paths():
    camera = Camera(50, 51, 6, 5)
    with pytest.raises(ValueError, match="1024"):
        Estimator(camera, WeightedPatch(), threads=1025)
    with pytest.raises(TypeError, match="integer"):
        Estimator(camera, WeightedPatch(), threads=True)


def test_reusable_estimator_owns_its_stencil():
    scene = plane_scene((19, 25))
    offsets = np.array([(0, 0), (1, 0), (0, 1)], dtype=np.int32)
    weights = np.ones(3)
    engine = Estimator(scene.camera, WeightedPatch(offsets=offsets, spatial_weights=weights))
    first = engine.estimate(scene.depth)
    offsets[:] = 0
    weights[:] = 0
    second = engine.estimate(scene.depth)
    np.testing.assert_array_equal(first.status, second.status)
    np.testing.assert_array_equal(first.normals, second.normals)


@pytest.mark.parametrize(
    "backend,kernel,spatial_sigma",
    [
        ("numpy", "direct", None),
        ("native", "direct", None),
        ("native", "optimized", None),
        ("native", "optimized", 1.5),
    ],
)
def test_normals_only_matches_full_wls_and_reuses_requested_buffer(backend, kernel, spatial_sigma):
    scene = plane_scene((15, 17))
    mask = np.zeros(scene.depth.shape, dtype=bool)
    mask[:6, :8] = True
    mask[9, 2:10] = True  # Collinear support
    mask[-1, -1] = True  # Isolated valid depth
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    method = WeightedPatch(EstimatorConfig(radius=2, spatial_sigma=spatial_sigma), backend, kernel)
    full = estimate(scene.depth, scene.camera, method, mask=mask)
    assert full.patch is not None
    assert {
        Status.OK,
        Status.INVALID_CENTER,
        Status.ILL_CONDITIONED,
        Status.INSUFFICIENT_SUPPORT,
    } <= set(full.status.ravel())
    engine = Estimator(scene.camera, replace(method, diagnostics=False))
    for dtype in (np.float32, np.float64):
        buffer = np.full((*mask.shape, 3), 123, dtype=dtype)
        result = engine.estimate(scene.depth, mask=mask, out=buffer)
        assert result.patch is None and result.normals is buffer
        np.testing.assert_allclose(
            result.normals, full.normals, rtol=0, atol=max(2e-13, np.finfo(dtype).eps)
        )
        np.testing.assert_array_equal(result.status, full.status)
        again = engine.estimate(np.full_like(scene.depth, np.nan), out=buffer)
        assert again.normals is buffer and np.isnan(result.normals).all()
        assert not np.shares_memory(result.status, again.status)
        np.testing.assert_array_equal(result.status, full.status)
    allocated = engine.estimate(scene.depth, mask=mask)
    assert allocated.normals.dtype == np.float32 and allocated.normals.flags.owndata
    np.testing.assert_array_equal(allocated.normals, full.normals.astype(np.float32))


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_normals_only_preserves_nonpositive_and_numerical_failures(backend):
    if backend == "native":
        pytest.importorskip("depth_normals._native")
    depth = np.ones((7, 7))
    depth[3:5, 4] = 10
    depth[3:5, 5] = 1 / 0.3
    depth[5, 4] = 1e-300
    camera = Camera(40, 40, 3, 3)
    method = WeightedPatch(
        offsets=[(1, 0), (2, 0), (1, 1), (2, 1)], spatial_weights=[1] * 4, backend=backend
    )
    weights = dict(pair_weights=np.ones((*depth.shape, 4)), confidence=np.ones_like(depth))
    full = estimate(depth, camera, method, **weights)
    assert full.status[3, 3] == Status.NONPOSITIVE_FIT
    assert full.status[4, 3] == Status.NUMERICAL_FAILURE
    compact = estimate(depth, camera, replace(method, diagnostics=False), **weights)
    np.testing.assert_array_equal(compact.status, full.status)
    np.testing.assert_array_equal(compact.normals, full.normals.astype(np.float32))


def test_normals_buffer_rejects_invalid_layout_and_overlapping_inputs():
    shape = (3, 4)
    camera = Camera(50, 51, 2, 1)
    depth = np.ones(shape)
    method = WeightedPatch(EstimatorConfig(radius=1), backend="numpy", diagnostics=False)
    engine = Estimator(camera, method)
    out = np.empty((*shape, 3))
    read_only = out.copy()
    read_only.flags.writeable = False
    unaligned = np.ndarray(out.shape, dtype=np.float64, buffer=bytearray(out.nbytes + 1), offset=1)
    for bad in (out[:, :, ::-1], read_only, unaligned, np.empty((*shape, 2))):
        with pytest.raises(ValueError, match="out"):
            engine.estimate(depth, out=bad)
    for bad in (out.astype(np.float16), out.tolist()):
        with pytest.raises(TypeError, match="out"):
            engine.estimate(depth, out=bad)
    mask_view = np.ndarray(shape, dtype=bool, buffer=out, strides=out.strides[:2])
    for arg, value in (("depth", out[..., 0]), ("confidence", out[..., 1]), ("mask", mask_view)):
        kwargs = {"depth": depth, arg: value}
        with pytest.raises(ValueError, match="overlap"):
            engine.estimate(**kwargs, out=out)
    pairs = np.ones((*shape, 9))
    with pytest.raises(ValueError, match="overlap"):
        engine.estimate(
            depth, pair_weights=pairs, out=pairs.reshape(-1)[: out.size].reshape(out.shape)
        )
    with pytest.raises(ValueError, match="diagnostics=False"):
        estimate(depth, camera, replace(method, diagnostics=True), out=out)
    with pytest.raises(TypeError, match="diagnostics"):
        WeightedPatch(diagnostics="false")


def test_one_native_estimator_accepts_concurrent_image_sizes_and_distinct_buffers():
    pytest.importorskip("depth_normals._native")
    camera = Camera(100, 95, 12, 10, skew=2)
    method = WeightedPatch(EstimatorConfig(radius=2, spatial_sigma=None), diagnostics=False)
    engine = Estimator(camera, method, threads=2)
    rng = np.random.default_rng(421)
    frames = [rng.uniform(0.8, 1.2, shape) for shape in [(90, 71), (19, 97), (81, 59), (93, 123)]]
    buffers = [np.empty((*frame.shape, 3), dtype=np.float64) for frame in frames]
    full = Estimator(camera, replace(method, diagnostics=True), threads=2)
    diagnostics = [full.estimate(frame) for frame in frames]
    expected = [
        engine.estimate(frame, out=np.empty_like(buffer)) for frame, buffer in zip(frames, buffers)
    ]
    with ThreadPoolExecutor(max_workers=len(frames)) as pool:
        futures = [
            pool.submit(engine.estimate, frame, out=buffer)
            for frame, buffer in zip(frames, buffers)
        ]
    for future, sequential, full_result, buffer in zip(futures, expected, diagnostics, buffers):
        actual = future.result()
        assert actual.normals is buffer
        np.testing.assert_array_equal(actual.status, sequential.status)
        np.testing.assert_array_equal(actual.normals, sequential.normals)
        np.testing.assert_array_equal(actual.status, full_result.status)
        np.testing.assert_allclose(actual.normals, full_result.normals, rtol=0, atol=2e-13)
