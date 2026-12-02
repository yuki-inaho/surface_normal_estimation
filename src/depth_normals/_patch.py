"""Validation, reusable stencil preparation, and backend dispatch."""

from __future__ import annotations

from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from .models import Camera, EstimatorConfig, NormalImage, NormalResult, thread_count

Backend = Literal["native", "numpy"]
Kernel = Literal["direct", "optimized"]
_MAX_STENCIL_CELLS = 4_000_000


def _real_array(value: object, name: str) -> NDArray[np.float64]:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numeric values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _normalized_weights(value: object, shape: tuple[int, ...], name: str) -> NDArray[np.float64]:
    array = _real_array(value, name)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    largest = float(np.max(array)) if array.size else 0.0
    # This removes only one global factor; all local regression minimizers stay unchanged.
    return array / largest if largest > 0 else array.copy()


def _prepare_stencil(
    config: EstimatorConfig, offsets: object | None, spatial_weights: object | None
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    if offsets is None:
        radius = config.radius
        if (2 * radius + 1) ** 2 > _MAX_STENCIL_CELLS:
            raise ValueError("requested square stencil exceeds the 4,000,000-cell allocation limit")
        dv, du = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        positions = np.column_stack((du.ravel(), dv.ravel())).astype(np.int32)
    else:
        raw = np.asarray(offsets)
        if raw.ndim != 2 or raw.shape[1] != 2 or raw.shape[0] == 0:
            raise ValueError("offsets must have nonempty shape (M, 2)")
        if raw.dtype.kind not in "iu":
            raise TypeError("offsets must contain integers in (du, dv) order")
        if np.any(raw < -(2**30)) or np.any(raw > 2**30):
            raise ValueError("offset values are too large for safe index arithmetic")
        positions = np.ascontiguousarray(raw, dtype=np.int32)
        if len(np.unique(positions, axis=0)) != len(positions):
            raise ValueError("offsets must be unique")
    if config.path_sigma is not None:
        radius = int(np.max(np.abs(positions.astype(np.int64))))
        if (2 * radius + 1) ** 2 > _MAX_STENCIL_CELLS:
            raise ValueError("path domain exceeds the 4,000,000-cell allocation limit")
    if spatial_weights is None:
        if config.spatial_sigma is None:
            weights = np.ones(len(positions), dtype=np.float64)
        else:
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                scaled = positions.astype(np.float64) / config.spatial_sigma
                weights = np.exp(-0.5 * np.sum(scaled * scaled, axis=1))
    else:
        weights = _normalized_weights(spatial_weights, (len(positions),), "spatial_weights")
    positions = positions.copy()
    weights = weights.copy()
    positions.setflags(write=False)
    weights.setflags(write=False)
    return positions, weights


class NormalEstimator:
    """Reusable configuration, prepared stencil and native scratch workspace.

    Independent calls may run concurrently. Callers must not mutate their input
    arrays while an estimation call is running. Output arrays never alias inputs.
    """

    def __init__(
        self,
        camera: Camera,
        config: EstimatorConfig | None = None,
        *,
        offsets: object | None = None,
        spatial_weights: object | None = None,
        backend: Backend = "native",
        threads: int = 1,
        kernel: Kernel = "optimized",
    ) -> None:
        if not isinstance(camera, Camera):
            raise TypeError("camera must be a Camera")
        if config is not None and not isinstance(config, EstimatorConfig):
            raise TypeError("config must be an EstimatorConfig")
        if backend not in ("native", "numpy"):
            raise ValueError("backend must be 'native' or 'numpy'")
        if kernel not in ("direct", "optimized"):
            raise ValueError("kernel must be 'direct' or 'optimized'")
        threads = thread_count(threads)
        if backend == "numpy" and threads != 1:
            raise ValueError("the NumPy reference backend supports threads=1 only")
        self.camera = camera
        self.config = config or EstimatorConfig()
        self.offsets, self.spatial_weights = _prepare_stencil(self.config, offsets, spatial_weights)
        self.backend, self.threads, self.kernel = backend, int(threads), kernel
        self._workspace = None

    def estimate(
        self,
        depth: object,
        *,
        mask: object | None = None,
        confidence: object | None = None,
        pair_weights: object | None = None,
    ) -> NormalResult:
        """Estimate normals from positive optical-axis depth (not Euclidean range)."""
        output, status = self.compute_arrays(
            depth, mask=mask, confidence=confidence, pair_weights=pair_weights, diagnostics=True
        )
        return NormalResult.from_arrays(cast(NDArray[np.float64], output), status)

    def compute_arrays(
        self,
        depth: object,
        *,
        diagnostics: bool,
        mask: object | None = None,
        confidence: object | None = None,
        pair_weights: object | None = None,
        out: NormalImage | None = None,
    ) -> tuple[NormalImage, NDArray[np.uint8]]:
        """Run the prepared backend into diagnostics or a validated normals buffer."""
        z = _real_array(depth, "depth")
        if z.ndim != 2 or any(n == 0 for n in z.shape):
            raise ValueError("depth must have a nonempty 2-D shape")
        supplied_mask = None
        if mask is not None:
            supplied_mask = np.asarray(mask)
            if supplied_mask.dtype.kind != "b":
                raise TypeError("mask must have bool dtype")
            if supplied_mask.shape != z.shape:
                raise ValueError("mask shape must match depth")
        pair_array = (
            np.empty((0, 0, 0), dtype=np.float64)
            if pair_weights is None
            else _normalized_weights(pair_weights, (*z.shape, len(self.offsets)), "pair_weights")
        )
        if diagnostics:
            if out is not None:
                raise ValueError(
                    "a normals output buffer requires WeightedPatch(diagnostics=False)"
                )
            output = np.empty((*z.shape, 10), dtype=np.float64)
        else:
            output = np.empty((*z.shape, 3), dtype=np.float32) if out is None else out
        status = np.empty(z.shape, dtype=np.uint8)
        if self.backend == "native":
            try:
                from . import _native
            except ImportError as error:
                raise RuntimeError(
                    "native extension is not installed; build the package or use backend='numpy'"
                ) from error
            if self._workspace is None:
                self._workspace = _native.Workspace()
            compute = _native.compute
            values = z
            valid = (
                np.empty((0, 0), dtype=np.uint8)
                if supplied_mask is None
                else np.ascontiguousarray(supplied_mask, dtype=np.uint8)
            )
        else:
            from .reference import compute

            valid = np.isfinite(z) & (z > 0)
            if supplied_mask is not None:
                valid &= supplied_mask
            values = np.zeros(z.shape, dtype=np.float64)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                np.divide(1.0, z, out=values, where=valid)
            valid &= np.isfinite(values) & (values > 0)
            values[~valid] = 0.0

        if confidence is not None:
            confidence_array = _normalized_weights(confidence, z.shape, "confidence")
        elif self.backend == "native":
            confidence_array = np.empty((0, 0), dtype=np.float64)
        else:
            confidence_array = np.ones(z.shape, dtype=np.float64)
        c, cfg = self.camera, self.config
        compute(
            values,
            confidence_array,
            valid,
            self.offsets,
            self.spatial_weights,
            pair_array,
            c.fx,
            c.fy,
            c.cx,
            c.cy,
            c.skew,
            cfg.range_sigma or 0.0,
            cfg.path_sigma or 0.0,
            cfg.path_tau,
            cfg.min_eigen_ratio,
            self.threads,
            self.kernel,
            output,
            status,
            **(
                {"input_is_depth": True, "workspace": self._workspace}
                if self.backend == "native"
                else {}
            ),
        )
        return output, status


def estimate_normals(
    depth: object,
    camera: Camera,
    *,
    config: EstimatorConfig | None = None,
    mask: object | None = None,
    confidence: object | None = None,
    offsets: object | None = None,
    spatial_weights: object | None = None,
    pair_weights: object | None = None,
    backend: Backend = "native",
    threads: int = 1,
    kernel: Kernel = "optimized",
) -> NormalResult:
    """Convenience function; use NormalEstimator to reuse a prepared stencil."""
    estimator = NormalEstimator(
        camera,
        config,
        offsets=offsets,
        spatial_weights=spatial_weights,
        backend=backend,
        threads=threads,
        kernel=kernel,
    )
    return estimator.estimate(depth, mask=mask, confidence=confidence, pair_weights=pair_weights)


def build_info() -> dict[str, object]:
    """Report the loaded native build; never silently claim a native fallback."""
    try:
        from . import _native
    except ImportError:
        return {"native_available": False, "openmp": False}
    return {"native_available": True, **_native.build_info()}
