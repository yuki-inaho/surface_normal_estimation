"""Public value objects. Image arrays use [v, u]; offsets use (du, dv)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

NormalImage = NDArray[np.float32] | NDArray[np.float64]


def _finite_real(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not np.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return number


def thread_count(threads: object) -> int:
    if isinstance(threads, (bool, np.bool_)) or not isinstance(threads, Integral):
        raise TypeError("threads must be an integer")
    if not 1 <= threads <= 1024:
        raise ValueError("threads must be in [1, 1024]")
    return int(threads)


class Status(IntEnum):
    """Reason a pixel is accepted or rejected. Invalid normals are always NaN."""

    OK = 0
    INVALID_CENTER = 1
    INSUFFICIENT_SUPPORT = 2
    ILL_CONDITIONED = 3
    NONPOSITIVE_FIT = 4
    NUMERICAL_FAILURE = 5


@dataclass(frozen=True)
class Camera:
    """Rectified pinhole intrinsics; depth is along the camera's positive z axis."""

    fx: float
    fy: float
    cx: float
    cy: float
    skew: float = 0.0

    def __post_init__(self) -> None:
        for name in ("fx", "fy", "cx", "cy", "skew"):
            object.__setattr__(
                self, name, _finite_real(getattr(self, name), name, positive=name in ("fx", "fy"))
            )

    @property
    def matrix(self) -> NDArray[np.float64]:
        return np.array([[self.fx, self.skew, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @classmethod
    def from_matrix(cls, matrix: object) -> Camera:
        k = np.asarray(matrix, dtype=np.float64)
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError("camera matrix must be a finite 3 by 3 matrix")
        if not np.array_equal(k[2], [0.0, 0.0, 1.0]) or k[1, 0] != 0:
            raise ValueError("camera matrix must have the calibrated upper-triangular form")
        return cls(k[0, 0], k[1, 1], k[0, 2], k[1, 2], k[0, 1])

    def rays(self, shape: tuple[int, int]) -> NDArray[np.float64]:
        """Return K^-1 [u,v,1]^T without unit-length normalization."""
        if len(shape) != 2 or any(not isinstance(n, Integral) or n < 1 for n in shape):
            raise ValueError("shape must contain two positive integers")
        v, u = np.indices(shape, dtype=np.float64)
        y = (v - self.cy) / self.fy
        x = (u - self.cx - self.skew * y) / self.fx
        return np.stack((x, y, np.ones_like(x)), axis=-1)


@dataclass(frozen=True)
class EstimatorConfig:
    """Weight and conditioning parameters; sigma values are inverse-depth units."""

    radius: int = 2
    spatial_sigma: float | None = 1.5
    range_sigma: float | None = None
    path_sigma: float | None = None
    path_tau: float = 1.0
    min_eigen_ratio: float = 1e-8

    def __post_init__(self) -> None:
        if isinstance(self.radius, (bool, np.bool_)) or not isinstance(self.radius, Integral):
            raise TypeError("radius must be an integer")
        if self.radius < 1:
            raise ValueError("radius must be at least 1")
        object.__setattr__(self, "radius", int(self.radius))
        for name in ("spatial_sigma", "range_sigma", "path_sigma"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite_real(value, name, positive=True))
        object.__setattr__(self, "path_tau", _finite_real(self.path_tau, "path_tau", positive=True))
        ratio = _finite_real(self.min_eigen_ratio, "min_eigen_ratio")
        if not 0 <= ratio < 1:
            raise ValueError("min_eigen_ratio must be in [0, 1)")
        object.__setattr__(self, "min_eigen_ratio", ratio)


@dataclass(frozen=True)
class NormalResult:
    """Views into one owned output allocation, plus status codes.

    condition is lambda_max/lambda_min. weight_sum refers to internally
    normalized weights, whereas effective_samples is invariant to common scaling.
    """

    normals: NDArray[np.float64]
    gradients: NDArray[np.float64]
    inverse_depth: NDArray[np.float64]
    condition: NDArray[np.float64]
    effective_samples: NDArray[np.float64]
    residual_rms: NDArray[np.float64]
    weight_sum: NDArray[np.float64]
    status: NDArray[np.uint8]

    @property
    def valid(self) -> NDArray[np.bool_]:
        return self.status == Status.OK

    @classmethod
    def from_arrays(cls, output: NDArray[np.float64], status: NDArray[np.uint8]) -> NormalResult:
        return cls(
            output[..., :3],
            output[..., 3:5],
            output[..., 5],
            output[..., 6],
            output[..., 7],
            output[..., 8],
            output[..., 9],
            status,
        )


@dataclass(frozen=True)
class Estimate:
    """Camera-facing unit vectors, NaN at invalid pixels, with status codes."""

    normals: NormalImage
    status: NDArray[np.uint8]
    planarity: NDArray[np.float64] | None = None
    patch: NormalResult | None = None
    support_count: NDArray[np.uint64] | None = None

    @property
    def valid(self) -> NDArray[np.bool_]:
        return self.status == Status.OK
