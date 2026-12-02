"""Typed algorithms and their per-camera prepared estimation kernels."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._patch import NormalEstimator
from .models import Camera, Estimate, EstimatorConfig, NormalImage, NormalResult, _finite_real

DepthImage = NDArray[np.float64]


class EstimationKernel(Protocol):
    """Compute one frame of optical-axis depth in metres using previously bound settings."""

    def __call__(
        self,
        depth_m: DepthImage,
        /,
        *,
        confidence: ArrayLike | None,
        pair_weights: ArrayLike | None,
    ) -> Estimate: ...


class EstimationMethod(Protocol):
    """Bind calibration and parallelism once; the returned kernel may be called concurrently."""

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel: ...


def _outputs(depth_m: DepthImage) -> tuple[DepthImage, NDArray[np.uint8]]:
    return np.empty((*depth_m.shape, 3), dtype=np.float64), np.empty(depth_m.shape, dtype=np.uint8)


def _unweighted(predict: Callable[[DepthImage], Estimate]) -> EstimationKernel:
    def run(
        depth_m: DepthImage, *, confidence: ArrayLike | None, pair_weights: ArrayLike | None
    ) -> Estimate:
        if confidence is not None or pair_weights is not None:
            raise ValueError("confidence and pair_weights require WeightedPatch")
        return predict(depth_m)

    return run


def _three_filters_depth(image: DepthImage) -> NDArray[np.float32]:
    # Normal sensor data needs just one cast. Inspect values only on a range exception.
    try:
        with np.errstate(over="raise", under="raise", invalid="ignore"):
            return image.astype(np.float32)
    except FloatingPointError:
        with np.errstate(all="ignore"):
            reduced = image.astype(np.float32)
        unrepresentable = (
            np.isfinite(image) & (image > 0) & ((reduced == 0) | ~np.isfinite(reduced))
        )
        if np.any(unrepresentable):
            raise ValueError(
                "3F2N requires positive finite depth representable in float32 metres"
            ) from None
        return reduced


def _local_geometry(
    camera: Camera, threads: int, *, cross: bool, tau_m: float, cutoff_m: float
) -> EstimationKernel:
    def predict(depth_m: DepthImage) -> Estimate:
        from . import _native

        normals, status = _outputs(depth_m)
        _native.local_geometry(
            depth_m,
            camera.fx,
            camera.fy,
            camera.cx,
            camera.cy,
            camera.skew,
            cross,
            tau_m,
            cutoff_m,
            threads,
            normals,
            status,
        )
        return Estimate(normals, status)

    return _unweighted(predict)


@dataclass(frozen=True)
class WeightedPatch:
    """Inverse-depth regression with a pixel radius.

    diagnostics=False returns float32 normals and uint8 status, with patch=None.
    Supply a float64 out buffer to retain float64 normals in this mode.
    """

    config: EstimatorConfig = EstimatorConfig()
    backend: Literal["native", "numpy"] = "native"
    kernel: Literal["direct", "optimized"] = "optimized"
    offsets: ArrayLike | None = None
    spatial_weights: ArrayLike | None = None
    diagnostics: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.diagnostics, (bool, np.bool_)):
            raise TypeError("diagnostics must be a bool")
        object.__setattr__(self, "diagnostics", bool(self.diagnostics))
        if self.offsets is not None:
            raw = np.asarray(self.offsets)
            if raw.ndim != 2 or raw.shape[1] != 2 or not len(raw):
                raise ValueError("offsets must have nonempty shape (M, 2)")
            if raw.dtype.kind not in "iu":
                raise TypeError("offsets must contain integers in (du, dv) order")
            object.__setattr__(self, "offsets", tuple(map(tuple, raw.tolist())))
        if self.spatial_weights is not None:
            raw = np.asarray(self.spatial_weights)
            if raw.ndim != 1:
                raise ValueError("spatial_weights must be a vector")
            if raw.dtype.kind not in "fiu":
                raise TypeError("spatial_weights must contain real numeric values")
            object.__setattr__(self, "spatial_weights", tuple(map(float, raw)))

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel:
        estimator = NormalEstimator(
            camera,
            self.config,
            offsets=self.offsets,
            spatial_weights=self.spatial_weights,
            backend=self.backend,
            kernel=self.kernel,
            threads=threads,
        )

        def predict(
            depth_m: DepthImage,
            *,
            confidence: ArrayLike | None,
            pair_weights: ArrayLike | None,
            out: NormalImage | None = None,
        ) -> Estimate:
            output, status = estimator.compute_arrays(
                depth_m,
                confidence=confidence,
                pair_weights=pair_weights,
                diagnostics=self.diagnostics,
                out=out,
            )
            if self.diagnostics:
                patch = NormalResult.from_arrays(cast(NDArray[np.float64], output), status)
                return Estimate(patch.normals, status, patch=patch)
            return Estimate(output, status)

        return predict


ThreeFiltersMode = Literal["3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"]


@dataclass(frozen=True)
class ThreeFilters:
    """3F2N base estimator and refinements from the portable reference fork."""

    mode: ThreeFiltersMode = "3f2n"
    gradient: Literal["finite_difference", "sobel"] = "finite_difference"
    aggregation: Literal["median", "mean"] = "median"
    ddm_sigma: float = 1.0
    ddm_lambda: float = 1.0
    ddm_iterations: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("3f2n", "3f2n+", "3f2n+corr", "3f2n+ddm"):
            raise ValueError("unsupported 3F2N mode")
        if self.gradient not in ("finite_difference", "sobel"):
            raise ValueError("gradient must be 'finite_difference' or 'sobel'")
        if self.aggregation not in ("median", "mean"):
            raise ValueError("aggregation must be 'median' or 'mean'")
        for name in ("ddm_sigma", "ddm_lambda"):
            value = _finite_real(getattr(self, name), name)
            if (
                not 0 <= value <= float(np.finfo(np.float32).max)
                or 0 < value <= float(np.finfo(np.float32).smallest_subnormal) / 2
            ):
                raise ValueError(f"{name} must fit a nonnegative float32")
            object.__setattr__(self, name, value)
        if isinstance(self.ddm_iterations, (bool, np.bool_)) or not isinstance(
            self.ddm_iterations, Integral
        ):
            raise TypeError("ddm_iterations must be an integer")
        if not 1 <= self.ddm_iterations <= np.iinfo(np.int32).max:
            raise ValueError("ddm_iterations must be a positive int32")
        object.__setattr__(self, "ddm_iterations", int(self.ddm_iterations))
        if self.mode != "3f2n+ddm" and (self.ddm_sigma, self.ddm_lambda, self.ddm_iterations) != (
            1,
            1,
            1,
        ):
            raise ValueError("DDM settings require the 3f2n+ddm mode")

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel:
        if camera.skew != 0:
            raise ValueError("3F2N requires zero camera skew")

        def predict(depth_m: DepthImage) -> Estimate:
            from . import _native

            normals, status = _outputs(depth_m)
            _native.three_filters(
                _three_filters_depth(depth_m),
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                self.mode,
                self.gradient == "sobel",
                self.aggregation == "median",
                threads,
                normals,
                status,
                self.ddm_sigma,
                self.ddm_lambda,
                self.ddm_iterations,
            )
            return Estimate(normals, status)

        return _unweighted(predict)


@dataclass(frozen=True)
class CrossProduct:
    """Cross product of two centered 3D secants."""

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel:
        return _local_geometry(camera, threads, cross=True, tau_m=0.0, cutoff_m=0.02)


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

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel:
        return _local_geometry(
            camera, threads, cross=False, tau_m=self.dag_tau_m or 0.0, cutoff_m=self.dag_cutoff_m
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

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel:
        def predict(depth_m: DepthImage) -> Estimate:
            from . import _native

            normals, status = _outputs(depth_m)
            planarity = np.empty(depth_m.shape, dtype=np.float64)
            count = np.empty(depth_m.shape, dtype=np.uint64)
            _native.radius_pca(
                depth_m,
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                camera.skew,
                self.radius_m,
                self.depth_sigma_m or 0.0,
                self.min_gap,
                threads,
                self.kernel == "scalar",
                normals,
                status,
                planarity,
                count,
            )
            return Estimate(normals, status, planarity=planarity, support_count=count)

        return _unweighted(predict)


Method = WeightedPatch | ThreeFilters | CrossProduct | DepthDerivative | RadiusPCA
