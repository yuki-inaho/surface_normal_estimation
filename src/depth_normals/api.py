"""Public depth-image validation and estimation dispatch."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .methods import (
    CrossProduct,
    DepthDerivative,
    EstimationKernel,
    EstimationMethod,
    Method,
    RadiusPCA,
    ThreeFilters,
    ThreeFiltersMode,
    WeightedPatch,
)
from .models import (
    Camera,
    Estimate,
    EstimatorConfig,
    NormalImage,
    NormalResult,
    Status,
    thread_count,
)
from .presets import get_method

__all__ = [
    "Camera",
    "CrossProduct",
    "DepthDerivative",
    "DepthUnit",
    "Estimate",
    "Estimator",
    "EstimatorConfig",
    "Method",
    "NormalResult",
    "RadiusPCA",
    "Status",
    "ThreeFilters",
    "ThreeFiltersMode",
    "WeightedPatch",
    "estimate",
]

DepthUnit = Literal["m", "mm"]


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
    """Bind a named, configured or user-supplied estimation method once per camera."""

    def __init__(
        self, camera: Camera, method: EstimationMethod | str = WeightedPatch(), *, threads: int = 1
    ) -> None:
        if not isinstance(camera, Camera):
            raise TypeError("camera must be a Camera")
        count = thread_count(threads)
        selected = get_method(method) if isinstance(method, str) else method
        bind = getattr(selected, "bind", None)
        if not callable(bind):
            raise TypeError("method must be a mode name or provide bind(camera, *, threads)")
        self._kernel: EstimationKernel = bind(camera, threads=count)
        if not callable(self._kernel):
            raise TypeError("method.bind must return a callable estimation kernel")

    def estimate(
        self,
        depth: ArrayLike,
        *,
        unit: DepthUnit = "m",
        mask: ArrayLike | None = None,
        confidence: ArrayLike | None = None,
        pair_weights: ArrayLike | None = None,
        out: NormalImage | None = None,
    ) -> Estimate:
        """Use out to reuse a normals buffer with WeightedPatch(diagnostics=False).

        The result refers to out, so a subsequent write to the same buffer replaces
        its normals. Concurrent calls must use separate output buffers.
        """
        image = _depth_metres(depth, unit, mask)
        if out is not None:
            if not isinstance(out, np.ndarray) or out.dtype not in (np.float32, np.float64):
                raise TypeError("out must be a float32 or float64 ndarray")
            if out.shape != (*image.shape, 3):
                raise ValueError("out must have shape (H, W, 3) matching depth")
            if not (out.flags.c_contiguous and out.flags.writeable and out.flags.aligned):
                raise ValueError("out must be writable, aligned and C-contiguous")
            for value in (depth, mask, confidence, pair_weights):
                if value is not None and np.shares_memory(out, value):
                    raise ValueError("out must not overlap input arrays")
            # Existing injected kernels receive their original keywords; kernels
            # supporting caller-owned output can opt into the extra keyword.
            run = cast(Callable[..., Estimate], self._kernel)
            return run(image, confidence=confidence, pair_weights=pair_weights, out=out)
        return self._kernel(image, confidence=confidence, pair_weights=pair_weights)


def estimate(
    depth: ArrayLike,
    camera: Camera,
    method: EstimationMethod | str = WeightedPatch(),
    *,
    unit: DepthUnit = "m",
    mask: ArrayLike | None = None,
    threads: int = 1,
    confidence: ArrayLike | None = None,
    pair_weights: ArrayLike | None = None,
    out: NormalImage | None = None,
) -> Estimate:
    """Estimate normals on one depth image. Use Estimator for repeated calls."""
    return Estimator(camera, method, threads=threads).estimate(
        depth, unit=unit, mask=mask, confidence=confidence, pair_weights=pair_weights, out=out
    )
