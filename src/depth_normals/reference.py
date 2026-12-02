"""Slow, independent design-matrix least-squares reference for verification.

This backend intentionally uses NumPy's SVD-based lstsq instead of the native
2 by 2 moment solve. It is an oracle for small inputs, not a production fallback.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .models import NormalImage, Status


def monotone_distances(
    rho: NDArray[np.float64],
    valid: NDArray[np.uint8],
    center: tuple[int, int],
    radius: int,
    sigma: float,
    tau: float = 1.0,
) -> NDArray[np.float64]:
    """Exact shortest costs in the specified outward four-neighbor DAG.

    center is (v, u), the returned array is indexed [dv+radius, du+radius].
    Costs use inverse-depth scale sigma and include division by the positive tau.
    """
    sqrt_tau = math.sqrt(tau)
    scale = sigma * sqrt_tau
    normal_scale = np.finfo(float).tiny <= scale < math.inf
    height, width = rho.shape
    v, u = center
    distances = np.full((2 * radius + 1, 2 * radius + 1), np.inf)
    if not valid[v, u]:
        return distances
    distances[radius, radius] = 0.0
    nodes = sorted(
        ((du, dv) for dv in range(-radius, radius + 1) for du in range(-radius, radius + 1)),
        key=lambda p: abs(p[0]) + abs(p[1]),
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for du, dv in nodes:
            if du == 0 and dv == 0:
                continue
            qu, qv = u + du, v + dv
            if not (0 <= qu < width and 0 <= qv < height and valid[qv, qu]):
                continue
            parents = []
            if du:
                parents.append((du - (1 if du > 0 else -1), dv))
            if dv:
                parents.append((du, dv - (1 if dv > 0 else -1)))
            for au, av in parents:
                pu, pv = u + au, v + av
                if 0 <= pu < width and 0 <= pv < height and valid[pv, pu]:
                    delta = rho[qv, qu] - rho[pv, pu]
                    difference = delta / scale if normal_scale else (delta / sqrt_tau) / sigma
                    cost = difference * difference
                    candidate = distances[av + radius, au + radius] + cost
                    distances[dv + radius, du + radius] = min(
                        distances[dv + radius, du + radius], candidate
                    )
    return distances


def compute(
    rho: NDArray[np.float64],
    confidence: NDArray[np.float64],
    valid: NDArray[np.uint8],
    offsets: NDArray[np.int32],
    spatial_weights: NDArray[np.float64],
    pair_weights: NDArray[np.float64],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    skew: float,
    range_sigma: float,
    path_sigma: float,
    path_tau: float,
    min_eigen_ratio: float,
    threads: int,
    kernel: str,
    out: NormalImage,
    status: NDArray[np.uint8],
) -> None:
    """Internal backend signature; validated inputs are supplied by api.py."""
    del threads, kernel
    height, width = rho.shape
    diagnostics = out.shape[-1] == 10
    out.fill(np.nan)
    status.fill(Status.INVALID_CENTER)
    radius = int(np.max(np.abs(offsets.astype(np.int64))))
    use_pairs = bool(pair_weights.size)
    for v in range(height):
        for u in range(width):
            if not valid[v, u]:
                continue
            target_u = u + offsets[:, 0].astype(np.int64)
            target_v = v + offsets[:, 1].astype(np.int64)
            inside = (target_u >= 0) & (target_u < width) & (target_v >= 0) & (target_v < height)
            indices = np.flatnonzero(inside)
            indices = indices[valid[target_v[indices], target_u[indices]].astype(bool)]
            points = offsets[indices].astype(np.float64)
            qu, qv = target_u[indices], target_v[indices]
            w = spatial_weights[indices] * confidence[qv, qu]
            observations = rho[qv, qu]
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                if range_sigma > 0:
                    w *= np.exp(-0.5 * ((observations - rho[v, u]) / range_sigma) ** 2)
                if path_sigma > 0:
                    distances = monotone_distances(rho, valid, (v, u), radius, path_sigma, path_tau)
                    cost = distances[offsets[indices, 1] + radius, offsets[indices, 0] + radius]
                    w *= np.exp(-cost)
                if use_pairs:
                    w *= pair_weights[v, u, indices]
            positive = np.isfinite(w) & (w > 0)
            w, points = w[positive], points[positive]
            observations = observations[positive]
            if diagnostics:
                out[v, u, 9] = np.sum(w)
            # Rescale once more locally for stable diagnostics at very small magnitudes.
            if len(w):
                w = w / float(np.max(w))
                sum_w = float(np.sum(w))
                if diagnostics:
                    out[v, u, 7] = sum_w * sum_w / float(w @ w)
            elif diagnostics:
                out[v, u, 7] = 0.0
            if len(w) < 3:
                status[v, u] = Status.INSUFFICIENT_SUPPORT
                continue
            mean_position = np.sum(w[:, None] * points, axis=0) / sum_w
            centered = points - mean_position
            covariance = (centered * w[:, None]).T @ centered
            eigenvalues = np.linalg.eigvalsh(covariance)
            largest, smallest = float(eigenvalues[1]), float(eigenvalues[0])
            if diagnostics:
                out[v, u, 6] = largest / smallest if smallest > 0 else np.inf
            if not (largest > 0 and smallest > min_eigen_ratio * largest):
                status[v, u] = Status.ILL_CONDITIONED
                continue
            origin = np.min(observations[w == 1.0])
            target = observations - origin
            design = np.column_stack((np.ones(len(points)), points))
            sqrt_w = np.sqrt(w)
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    coefficients, _, _, _ = np.linalg.lstsq(
                        design * sqrt_w[:, None], target * sqrt_w, rcond=None
                    )
                    residual = target - design @ coefficients
                    rms = np.sqrt(np.dot(w, residual * residual) / sum_w)
                beta = origin + coefficients[0]
                gu, gv = coefficients[1:]
                with np.errstate(over="ignore", invalid="ignore"):
                    m = np.array(
                        [fx * gu, skew * gu + fy * gv, (cx - u) * gu + (cy - v) * gv + beta]
                    )
                scale = float(np.max(np.abs(m)))
                scaled_normal = m / scale if np.isfinite(scale) and scale > 0 else m
                magnitude = math.hypot(*scaled_normal)
            except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
                status[v, u] = Status.NUMERICAL_FAILURE
                continue
            if not (
                np.isfinite(coefficients).all()
                and np.isfinite(beta)
                and np.isfinite(m).all()
                and np.isfinite(rms)
                and np.isfinite(magnitude)
                and magnitude > 0
            ):
                status[v, u] = Status.NUMERICAL_FAILURE
                continue
            if diagnostics:
                out[v, u, 8] = rms
            if beta <= 0:
                status[v, u] = Status.NONPOSITIVE_FIT
                continue
            out[v, u, :3] = -scaled_normal / magnitude
            if diagnostics:
                out[v, u, 3:6] = (gu, gv, beta)
            status[v, u] = Status.OK
