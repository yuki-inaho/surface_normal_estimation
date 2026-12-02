"""Regression bounds for the public API on the five synthetic notebook scenes."""

import numpy as np
import pytest

from depth_normals import estimate
from depth_normals.demo import demo_methods, demo_scenes
from depth_normals.metrics import prediction_metrics

# QVGA, using the notebook's seeded observations and camera. Bounds are rounded
# outward from the initial evaluation to allow numerical and algorithmic improvements.
# Order: sphere p95, noisy plane p95, noisy step p95 (degrees), noisy step coverage.
LIMITS = {
    "WLS uniform": (2.5, 3.5, 5.0, 0.98),
    "WLS Gaussian": (1.3, 12.0, 16.0, 0.98),
    "WLS path DP": (1.3, 12.0, 16.0, 0.98),
    "3F2N": (0.6, 110.0, 103.0, 0.66),
    "3F2N+ curvature": (2.3, 96.0, 92.0, 0.66),
    "3F2N+ correlation": (1.0, 102.0, 95.0, 0.66),
    "3F2N+ DDM": (2.3, 96.0, 92.0, 0.66),
    "D2NT": (0.4, 45.0, 50.0, 0.66),
    "D2NT DAG": (0.7, 47.0, 65.0, 0.80),
    "Cross product": (0.4, 45.0, 50.0, 0.66),
    "Radius PCA 25 mm": (0.6, 6.0, 8.0, 0.98),
}

EDGE_PRESERVING = {"WLS path DP", "3F2N+ curvature", "3F2N+ DDM", "D2NT DAG", "Radius PCA 25 mm"}


@pytest.fixture(scope="module")
def scenes():
    return {scene.name: scene for scene in demo_scenes((240, 320))}


@pytest.mark.parametrize("method_name", list(demo_methods()))
@pytest.mark.parametrize(
    "scene_name", ["plane", "step", "sphere", "noisy_plane", "noisy_missing_step"]
)
def test_synthetic_e2e(scenes, scene_name, method_name):
    scene = scenes[scene_name]
    method = demo_methods()[method_name]
    result = estimate(scene.depth, scene.camera, method, threads=2)
    observed = scene.truth_valid & np.isfinite(scene.depth) & (scene.depth > 0)
    assert not np.any(result.valid & ~observed)
    metrics = prediction_metrics(
        result, scene.truth_normals, truth_valid=observed, boundary_mask=scene.boundary_mask
    )

    sphere_p95, noisy_plane_p95, noisy_step_p95, noisy_step_coverage = LIMITS[method_name]
    max_p95 = {
        "plane": 0.1,
        "step": 0.1,
        "sphere": sphere_p95,
        "noisy_plane": noisy_plane_p95,
        "noisy_missing_step": noisy_step_p95,
    }[scene_name]
    min_coverage = noisy_step_coverage if scene_name == "noisy_missing_step" else 0.96
    assert metrics["truth_count"] == np.count_nonzero(observed)
    assert metrics["coverage"] >= min_coverage
    assert metrics["individual"]["all"]["p95"] < max_p95

    if scene_name == "step":
        assert metrics["regions"]["boundary"]["coverage"] > 0.96
        if method_name in EDGE_PRESERVING:
            assert metrics["individual"]["boundary"]["p95"] < 0.1
