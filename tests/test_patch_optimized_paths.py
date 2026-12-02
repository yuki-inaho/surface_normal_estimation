"""Exercise the exact fast-path preconditions added after the first measurement."""

import numpy as np
import pytest

from depth_normals._patch import Camera, EstimatorConfig, estimate_normals


@pytest.mark.parametrize("weighting", ["fixed", "range", "path", "both"])
def test_local_missing_detection_and_known_maximum_weight_match_independent_lstsq(weighting):
    pytest.importorskip("depth_normals._native")
    rng = np.random.default_rng(9201)
    shape = (13, 17)
    v, u = np.indices(shape)
    depth = 1 / (0.6 + 0.002 * u - 0.001 * v + rng.normal(0, 0.005, shape))
    depth[4, 5] = np.nan
    depth[8, 12] = np.nan
    camera = Camera(85, 78, 8, 6, 9)
    config = EstimatorConfig(
        range_sigma=0.03 if weighting in {"range", "both"} else None,
        path_sigma=0.03 if weighting in {"path", "both"} else None,
    )
    reference = estimate_normals(depth, camera, config=config, backend="numpy")
    for kernel in ("direct", "optimized"):
        result = estimate_normals(depth, camera, config=config, kernel=kernel)
        np.testing.assert_array_equal(result.status, reference.status)
        for field in (
            "normals",
            "gradients",
            "inverse_depth",
            "condition",
            "effective_samples",
            "residual_rms",
            "weight_sum",
        ):
            np.testing.assert_allclose(
                getattr(result, field),
                getattr(reference, field),
                atol=3e-12,
                rtol=3e-10,
                equal_nan=True,
                err_msg=field,
            )
