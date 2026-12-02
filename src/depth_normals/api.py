"""Typed public entry point for calibrated, rectified depth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._patch import NormalEstimator
from .models import Camera, EstimatorConfig, NormalResult, Status, _finite_real, thread_count

DepthUnit = Literal["m", "mm"]


@dataclass(frozen=True)
class WeightedPatch:
    """Inverse-depth regression. The radius in config is in pixels."""

    config: EstimatorConfig = EstimatorConfig()
    backend: Literal["native", "numpy"] = "native"
    kernel: Literal["direct", "optimized"] = "optimized"
    offsets: ArrayLike | None = None
    spatial_weights: ArrayLike | None = None


ThreeFiltersMode = Literal["3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"]


@dataclass(frozen=True)
class ThreeFilters:
    """3F2N base estimator and refinements from the portable reference fork."""

    mode: ThreeFiltersMode = "3f2n"
    gradient: Literal["finite_difference", "sobel"] = "finite_difference"
    aggregation: Literal["median", "mean"] = "median"

    def __post_init__(self) -> None:
        if self.mode not in ("3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"):
            raise ValueError("unsupported 3F2N mode")
        if self.gradient not in ("finite_difference", "sobel"):
            raise ValueError("gradient must be 'finite_difference' or 'sobel'")
        if self.aggregation not in ("median", "mean"):
            raise ValueError("aggregation must be 'median' or 'mean'")


@dataclass(frozen=True)
class CrossProduct:
    """Cross product of two centered 3D secants."""


@dataclass(frozen=True)
class DepthDerivative:
    """Depth derivative (D2NT), with optional discontinuity-aware gradients."""

    dag_tau_m: float | None = None
    dag_cutoff_m: float = 0.02

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dag_cutoff_m", _finite_real(self.dag_cutoff_m, "dag_cutoff_m", positive=True)
        )
        if self.dag_tau_m is not None:
            object.__setattr__(
                self, "dag_tau_m", _finite_real(self.dag_tau_m, "dag_tau_m", positive=True)
            )


@dataclass(frozen=True)
class RadiusPCA:
    """Fit a 3D covariance in a metric Euclidean ball around each observation."""

    radius_m: float = 0.025
    depth_sigma_m: float | None = None
    min_gap: float = 1e-6
    kernel: Literal["auto", "scalar"] = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "radius_m", _finite_real(self.radius_m, "radius_m", positive=True))
        object.__setattr__(self, "min_gap", _finite_real(self.min_gap, "min_gap", positive=True))
        if self.kernel not in ("auto", "scalar"):
            raise ValueError("radius kernel must be auto or scalar")
        if self.min_gap >= 1:
            raise ValueError("min_gap must be in (0, 1)")
        if self.depth_sigma_m is not None:
            object.__setattr__(
                self,
                "depth_sigma_m",
                _finite_real(self.depth_sigma_m, "depth_sigma_m", positive=True),
            )


Method = WeightedPatch | ThreeFilters | CrossProduct | DepthDerivative | RadiusPCA


@dataclass(frozen=True)
class Estimate:
    """Camera-facing unit vectors, NaN at invalid pixels, with status codes."""

    normals: NDArray[np.float64]
    status: NDArray[np.uint8]
    planarity: NDArray[np.float64] | None = None
    patch: NormalResult | None = None
    support_count: NDArray[np.uint64] | None = None

    @property
    def valid(self) -> NDArray[np.bool_]:
        return self.status == Status.OK


def _depth_metres(depth: ArrayLike, unit: DepthUnit, mask: ArrayLike | None) -> NDArray[np.float64]:
    source = np.asarray(depth)
    if source.ndim != 2 or not source.size:
        raise ValueError("depth must be a non-empty (H, W) image")
    if source.dtype.kind not in "uif":
        raise TypeError("depth must contain real numbers")
    if unit not in ("m", "mm"):
        raise ValueError("unit must be 'm' or 'mm'")
    image = np.ascontiguousarray(source, dtype=np.float64)
    if unit == "mm":
        image = image / 1000.0
        image[source == 65535] = np.nan
    if mask is not None:
        support = np.asarray(mask)
        if support.dtype != np.bool_:
            raise TypeError("mask must have bool dtype")
        if support.shape != image.shape:
            raise ValueError("mask shape must match depth")
        image = np.where(support, image, np.nan)
    return image


class Estimator:
    """Reuse the method configuration and any precomputed stencil across images."""

    def __init__(
        self, camera: Camera, method: Method = WeightedPatch(), *, threads: int = 1
    ) -> None:
        if not isinstance(camera, Camera):
            raise TypeError("camera must be a Camera")
        threads = thread_count(threads)
        self._camera = camera
        self._method = method
        self._threads = threads
        self._patch: NormalEstimator | None = None
        if isinstance(method, WeightedPatch):
            self._patch = NormalEstimator(
                camera,
                method.config,
                offsets=method.offsets,
                spatial_weights=method.spatial_weights,
                backend=method.backend,
                kernel=method.kernel,
                threads=threads,
            )
        elif isinstance(method, ThreeFilters):
            if camera.skew != 0:
                raise ValueError("3F2N requires zero camera skew")
        elif not isinstance(method, (CrossProduct, DepthDerivative, RadiusPCA)):
            raise TypeError("method must be a supported estimation configuration")

    def estimate(
        self,
        depth: ArrayLike,
        *,
        unit: DepthUnit = "m",
        mask: ArrayLike | None = None,
        confidence: ArrayLike | None = None,
        pair_weights: ArrayLike | None = None,
    ) -> Estimate:
        image = _depth_metres(depth, unit, mask)
        if self._patch is not None:
            result = self._patch.estimate(image, confidence=confidence, pair_weights=pair_weights)
            return Estimate(result.normals, result.status, patch=result)
        if confidence is not None or pair_weights is not None:
            raise ValueError("confidence and pair_weights require WeightedPatch")
        from . import _native

        camera, method = self._camera, self._method
        normals = np.empty((*image.shape, 3), dtype=np.float64)
        status = np.empty(image.shape, dtype=np.uint8)
        if isinstance(method, ThreeFilters):
            with np.errstate(over="ignore", under="ignore"):
                image32 = image.astype(np.float32)
            _native.three_filters(
                image32,
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                method.mode,
                method.gradient == "sobel",
                method.aggregation == "median",
                self._threads,
                normals,
                status,
            )
        elif isinstance(method, RadiusPCA):
            planarity = np.empty(image.shape, dtype=np.float64)
            support = np.empty(image.shape, dtype=np.uint64)
            _native.radius_pca(
                image,
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                camera.skew,
                method.radius_m,
                method.depth_sigma_m or 0.0,
                method.min_gap,
                self._threads,
                method.kernel == "scalar",
                normals,
                status,
                planarity,
                support,
            )
            return Estimate(normals, status, planarity=planarity, support_count=support)
        else:
            derivative = method if isinstance(method, DepthDerivative) else DepthDerivative()
            _native.local_geometry(
                image,
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                camera.skew,
                isinstance(method, CrossProduct),
                derivative.dag_tau_m or 0.0,
                derivative.dag_cutoff_m,
                self._threads,
                normals,
                status,
            )
        return Estimate(normals, status)


def estimate(
    depth: ArrayLike,
    camera: Camera,
    method: Method = WeightedPatch(),
    *,
    unit: DepthUnit = "m",
    mask: ArrayLike | None = None,
    threads: int = 1,
    confidence: ArrayLike | None = None,
    pair_weights: ArrayLike | None = None,
) -> Estimate:
    """Estimate normals on one depth image. Use Estimator for repeated calls."""
    return Estimator(camera, method, threads=threads).estimate(
        depth, unit=unit, mask=mask, confidence=confidence, pair_weights=pair_weights
    )
