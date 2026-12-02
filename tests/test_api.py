import numpy as np
import pytest

from depth_normals import Camera, Estimator, Status, WeightedPatch, estimate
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
