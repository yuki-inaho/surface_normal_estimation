"""Deterministic synthetic scenes and method presets used by the comparison."""

from __future__ import annotations

import numpy as np

from .presets import demo_methods as demo_methods
from .synthetic import SyntheticScene, corrupt_scene, plane_scene, sphere_scene

SEED = 20261202


def tilted_step(shape: tuple[int, int]) -> SyntheticScene:
    near = plane_scene(shape, normal=(0.12, 0.10, -1), distance=1.6)
    far = plane_scene(shape, normal=(-0.25, -0.20, -1), distance=2.8)
    split = shape[1] // 2
    cols = np.arange(shape[1])[None, :]
    left = cols < split
    boundary = np.broadcast_to((cols >= split - 4) & (cols < split + 4), shape).copy()
    return SyntheticScene(
        "step",
        np.where(left, near.depth, far.depth),
        np.where(left[..., None], near.truth_normals, far.truth_normals),
        np.where(left, near.truth_valid, far.truth_valid),
        boundary,
        near.camera,
        {
            "kind": "step",
            "split_column": split,
            "boundary_width_px": 4,
            "left": near.metadata,
            "right": far.metadata,
        },
    )


def noisy_step(shape: tuple[int, int]) -> SyntheticScene:
    return corrupt_scene(
        tilted_step(shape),
        noise_sigma=0.003,
        missing_fraction=0.08,
        seed=SEED + 1,
        name="noisy_missing_step",
    )


def demo_scenes(shape: tuple[int, int] = (120, 160)) -> tuple[SyntheticScene, ...]:
    plane = plane_scene(shape)
    return (
        plane,
        tilted_step(shape),
        sphere_scene(shape, boundary_width=4),
        corrupt_scene(plane, noise_sigma=0.003, seed=SEED, name="noisy_plane"),
        noisy_step(shape),
    )
