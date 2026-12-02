"""Analytic scenes with normals independent of the normal estimator.

All depth values are optical-axis distances in metres. Corruptions change only
the observations; their original geometric ground truth is retained.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .models import Camera


@dataclass(frozen=True)
class SyntheticScene:
    """One observation and its analytically generated geometric reference."""

    name: str
    depth: NDArray[np.float64]
    truth_normals: NDArray[np.float64]
    truth_valid: NDArray[np.bool_]
    boundary_mask: NDArray[np.bool_]
    camera: Camera
    metadata: dict[str, Any]


def _shape(shape: tuple[int, int]) -> tuple[int, int]:
    if len(shape) != 2 or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n <= 0 for n in shape
    ):
        raise ValueError("shape must contain two positive integers")
    return int(shape[0]), int(shape[1])


def _scalar(value: Real, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _camera(shape: tuple[int, int], camera: Camera | None) -> Camera:
    if camera is None:
        height, width = shape
        return Camera(max(shape), max(shape), (width - 1) / 2, (height - 1) / 2)
    if not isinstance(camera, Camera):
        raise TypeError("camera must be a Camera")
    return camera


def _rays(shape: tuple[int, int], camera: Camera) -> NDArray[np.float64]:
    """Back-project by a matrix inverse, independently of Camera.rays()."""
    v, u = np.indices(shape, dtype=np.float64)
    pixels = np.stack((u, v, np.ones(shape)), axis=-1)
    matrix = np.array(
        [[camera.fx, camera.skew, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]]
    )
    return pixels @ np.linalg.inv(matrix).T


def _width(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError("boundary_width must be a nonnegative integer")
    return int(value)


def _inner_boundary(mask: NDArray[np.bool_], width: int) -> NDArray[np.bool_]:
    """Chebyshev-width band inside a silhouette; image cropping is not an edge."""
    if width == 0:
        return np.zeros_like(mask)
    height, columns = mask.shape
    padded = np.pad(mask, width, constant_values=True)
    eroded = mask.copy()
    for dv in range(2 * width + 1):
        for du in range(2 * width + 1):
            eroded &= padded[dv : dv + height, du : du + columns]
    return mask & ~eroded


def plane_scene(
    shape: tuple[int, int] = (96, 128),
    *,
    camera: Camera | None = None,
    normal: tuple[float, float, float] = (0.12, -0.08, -1.0),
    distance: float = 2.0,
    name: str = "plane",
) -> SyntheticScene:
    """Intersect rays with ``unit(normal) . X = -distance``.

    ``normal`` must point towards the camera at the principal ray (negative z).
    Rays without a positive, finite intersection are marked invalid. ``distance``
    is the perpendicular distance to the plane, not its central optical depth.
    """
    shape = _shape(shape)
    camera = _camera(shape, camera)
    distance = _scalar(distance, "distance", positive=True)
    direction = np.asarray(normal, dtype=np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all() or direction[2] >= 0:
        raise ValueError("normal must be a finite 3-vector with negative z component")
    direction = direction / np.max(np.abs(direction))
    direction = direction / np.linalg.norm(direction)
    rays = _rays(shape, camera)
    denominator = rays @ direction
    depth = np.full(shape, np.nan, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        np.divide(-distance, denominator, out=depth, where=denominator < 0)
    valid = np.isfinite(depth) & (depth > 0)
    depth[~valid] = np.nan
    normals = np.full((*shape, 3), np.nan, dtype=np.float64)
    normals[valid] = direction
    return SyntheticScene(
        name,
        depth,
        normals,
        valid,
        np.zeros(shape, dtype=bool),
        camera,
        {
            "kind": "plane",
            "normal": direction.tolist(),
            "distance": distance,
            "depth_unit": "metre",
        },
    )


def step_scene(
    shape: tuple[int, int] = (96, 128),
    *,
    camera: Camera | None = None,
    near_depth: float = 1.5,
    far_depth: float = 3.0,
    split_column: int | None = None,
    boundary_width: int = 2,
    name: str = "step",
) -> SyntheticScene:
    """Two frontoparallel planes separated between columns ``split-1`` and ``split``.

    Every sampled centre belongs to one plane, so its true normal is defined.
    The boundary mask includes ``boundary_width`` columns on each side.
    """
    shape = _shape(shape)
    camera = _camera(shape, camera)
    near_depth = _scalar(near_depth, "near_depth", positive=True)
    far_depth = _scalar(far_depth, "far_depth", positive=True)
    if near_depth >= far_depth:
        raise ValueError("near_depth must be smaller than far_depth")
    split = shape[1] // 2 if split_column is None else split_column
    if (
        isinstance(split, (bool, np.bool_))
        or not isinstance(split, Integral)
        or not 0 < split < shape[1]
    ):
        raise ValueError("split_column must lie strictly inside the image")
    split = int(split)
    width = _width(boundary_width)
    depth = np.full(shape, far_depth, dtype=np.float64)
    depth[:, :split] = near_depth
    normals = np.zeros((*shape, 3), dtype=np.float64)
    normals[..., 2] = -1
    valid = np.ones(shape, dtype=bool)
    boundary = np.zeros(shape, dtype=bool)
    boundary[:, max(0, split - width) : min(shape[1], split + width)] = True
    return SyntheticScene(
        name,
        depth,
        normals,
        valid,
        boundary,
        camera,
        {
            "kind": "step",
            "near_depth": near_depth,
            "far_depth": far_depth,
            "split_column": split,
            "boundary_width": width,
            "depth_unit": "metre",
        },
    )


def sphere_scene(
    shape: tuple[int, int] = (96, 128),
    *,
    camera: Camera | None = None,
    center: tuple[float, float, float] = (0.0, 0.0, 3.0),
    radius: float = 0.75,
    boundary_width: int = 2,
    name: str = "sphere",
) -> SyntheticScene:
    """Nearest intersections with a sphere wholly in front of the camera.

    Normals are the analytic radial vectors, oriented towards the camera on the
    visible hemisphere. Tangent rays and rays missing the sphere are invalid.
    """
    shape = _shape(shape)
    camera = _camera(shape, camera)
    radius = _scalar(radius, "radius", positive=True)
    center_array = np.asarray(center, dtype=np.float64)
    if (
        center_array.shape != (3,)
        or not np.isfinite(center_array).all()
        or center_array[2] <= radius
    ):
        raise ValueError("center must be a finite 3-vector with center.z > radius")
    width = _width(boundary_width)
    rays = _rays(shape, camera)
    coefficient = np.einsum("...i,...i->...", rays, rays)
    projection = rays @ center_array
    constant = float(center_array @ center_array - radius * radius)
    discriminant = projection * projection - coefficient * constant
    valid = (discriminant > 0) & (projection > 0)
    # Equivalent to the smaller quadratic root, without subtracting close values.
    denominator = projection + np.sqrt(np.maximum(discriminant, 0))
    depth = np.full(shape, np.nan, dtype=np.float64)
    np.divide(constant, denominator, out=depth, where=valid & (denominator > 0))
    valid &= np.isfinite(depth) & (depth > 0)
    depth[~valid] = np.nan
    normals = np.full((*shape, 3), np.nan, dtype=np.float64)
    vectors = depth[valid, None] * rays[valid] - center_array
    normals[valid] = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    return SyntheticScene(
        name,
        depth,
        normals,
        valid,
        _inner_boundary(valid, width),
        camera,
        {
            "kind": "sphere",
            "center": center_array.tolist(),
            "radius": radius,
            "boundary_width": width,
            "depth_unit": "metre",
        },
    )


def corrupt_scene(
    scene: SyntheticScene,
    *,
    noise_sigma: float = 0.0,
    missing_fraction: float = 0.0,
    seed: int = 0,
    name: str | None = None,
) -> SyntheticScene:
    """Add Gaussian depth noise and independent Bernoulli missing observations.

    The fraction is a probability, not an exact target count. Nonpositive noisy
    observations become NaN. Analytic truth and boundary labels are unchanged.
    """
    if not isinstance(scene, SyntheticScene):
        raise TypeError("scene must be a SyntheticScene")
    sigma = _scalar(noise_sigma, "noise_sigma")
    fraction = _scalar(missing_fraction, "missing_fraction")
    if fraction > 1:
        raise ValueError("missing_fraction must be in [0, 1]")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    depth = scene.depth.copy()
    observed = np.isfinite(depth) & (depth > 0)
    if sigma > 0:
        with np.errstate(over="ignore", invalid="ignore"):
            depth[observed] += rng.normal(0.0, sigma, int(observed.sum()))
    missing = observed & (rng.random(depth.shape) < fraction)
    depth[missing | ~np.isfinite(depth) | (depth <= 0)] = np.nan
    metadata = deepcopy(scene.metadata)
    metadata["corruption"] = {
        "noise_sigma": sigma,
        "missing_fraction": fraction,
        "seed": int(seed),
        "missing_count": int(missing.sum()),
        "observed_count": int(np.isfinite(depth).sum()),
    }
    return SyntheticScene(
        name or f"{scene.name}_corrupted",
        depth,
        scene.truth_normals.copy(),
        scene.truth_valid.copy(),
        scene.boundary_mask.copy(),
        scene.camera,
        metadata,
    )
