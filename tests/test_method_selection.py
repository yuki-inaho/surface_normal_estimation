import json
from dataclasses import asdict

import numpy as np
import pytest

from depth_normals import Estimate, Estimator, WeightedPatch, available_modes, estimate, get_method
from depth_normals.demo import demo_methods
from depth_normals.synthetic import plane_scene


def test_named_modes_match_the_typed_presets():
    scene = plane_scene((24, 32))
    assert len(set(available_modes())) == len(demo_methods()) == 11
    assert [get_method(name) for name in available_modes()] == list(demo_methods().values())
    for mode in available_modes():
        named = estimate(scene.depth, scene.camera, mode)
        typed = Estimator(scene.camera, get_method(mode)).estimate(scene.depth)
        np.testing.assert_array_equal(named.status, typed.status)
        np.testing.assert_array_equal(named.normals, typed.normals)
    assert list(demo_methods(["d2nt", "wls-uniform"])) == ["D2NT", "WLS uniform"]
    with pytest.raises(ValueError, match="at least one"):
        demo_methods([])
    with pytest.raises(ValueError, match="3f2n"):
        Estimator(scene.camera, "unknown")


def test_custom_method_binds_once_and_receives_normalised_images():
    scene = plane_scene((12, 16))
    calls = []

    class Recorder:
        def bind(self, camera, *, threads):
            calls.append((camera, threads))

            def predict(depth_m, *, confidence, pair_weights):
                assert confidence is None and pair_weights is None
                assert depth_m.dtype == np.float64 and depth_m.flags.c_contiguous
                assert depth_m[0, 0] == 1.25 and np.isnan(depth_m[0, 1:3]).all()
                return Estimate(np.zeros((*depth_m.shape, 3)), np.ones(depth_m.shape, dtype="u1"))

            return predict

    engine = Estimator(scene.camera, Recorder(), threads=3)
    depth = np.full((4, 6), 1250, dtype="u2")
    depth[0, 1] = 65535
    mask = np.ones_like(depth, dtype=bool)
    mask[0, 2] = False
    for _ in range(2):
        result = engine.estimate(depth, unit="mm", mask=mask)
        assert not result.valid.any()
    assert calls == [(scene.camera, 3)]
    assert depth[0, 1] == 65535


def test_patch_config_is_an_immutable_serialisable_value():
    offsets = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.int32)
    weights = np.array([1, 0.5, 0.75], dtype=np.float32)
    first = WeightedPatch(offsets=offsets, spatial_weights=weights)
    other = WeightedPatch(offsets=offsets.copy(), spatial_weights=weights.tolist())
    offsets[:] = 0
    weights[:] = 0
    assert first == other and hash(first) == hash(other)
    assert json.loads(json.dumps(asdict(first)))["offsets"][2] == [0, 1]


@pytest.mark.parametrize("value", [1e-300, 1e200])
def test_three_filters_reports_unrepresentable_positive_depth(value):
    scene = plane_scene((12, 16))
    depth = scene.depth.copy()
    depth[2, 3] = value
    with pytest.raises(ValueError, match="float32"):
        estimate(depth, scene.camera, "3f2n")
    depth[2, 3] = -value
    assert not estimate(depth, scene.camera, "3f2n").valid[2, 3]


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"ddm_sigma": -1}, ValueError),
        ({"ddm_lambda": np.inf}, ValueError),
        ({"ddm_iterations": True}, TypeError),
        ({"ddm_iterations": 0}, ValueError),
        ({"mode": "3f2n+", "ddm_lambda": 5}, ValueError),
    ],
)
def test_ddm_settings_reject_unsupported_values(kwargs, error):
    from depth_normals import ThreeFilters

    with pytest.raises(error):
        ThreeFilters(**{"mode": "3f2n+ddm", **kwargs})
