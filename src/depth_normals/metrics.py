"""Normal accuracy with explicit coverage and shared evaluation masks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _normal_array(value: object, name: str) -> NDArray[np.float64]:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name} must be a real array of shape (H, W, 3)")
    return np.asarray(array, dtype=np.float64)


def _mask(value: object, shape: tuple[int, int], name: str) -> NDArray[np.bool_]:
    array = np.asarray(value)
    if array.dtype.kind != "b" or array.shape != shape:
        raise ValueError(f"{name} must be a boolean array of shape {shape}")
    return array


def _unit_normals(array: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Normalize without overflowing for large finite vector magnitudes."""
    scale = np.max(np.abs(array), axis=-1)
    valid = np.isfinite(array).all(axis=-1) & (scale > 0)
    unit = np.full_like(array, np.nan)
    scaled = array[valid] / scale[valid, None]
    unit[valid] = scaled / np.sqrt(np.sum(scaled * scaled, axis=-1, keepdims=True))
    return unit, valid


def angular_error_degrees(
    estimate: object,
    truth: object,
    valid: object | None = None,
) -> NDArray[np.float64]:
    """Oriented angle in [0, 180] degrees, with NaN for invalid vectors.

    atan2 of cross-product magnitude and dot product remains accurate near zero.
    Nonunit inputs are accepted, but a zero or nonfinite vector is invalid.
    ``valid`` can further restrict the reported pixels; it never repairs vectors.
    """
    estimated = _normal_array(estimate, "estimate")
    reference = _normal_array(truth, "truth")
    if estimated.shape != reference.shape:
        raise ValueError("estimate and truth must have equal shapes")
    estimated_unit, predicted_valid = _unit_normals(estimated)
    truth_unit, truth_valid = _unit_normals(reference)
    active = predicted_valid & truth_valid
    if valid is not None:
        active &= _mask(valid, active.shape, "valid")
    result = np.full(active.shape, np.nan, dtype=np.float64)
    left, right = estimated_unit[active], truth_unit[active]
    cross_length = np.linalg.norm(np.cross(left, right), axis=-1)
    dot = np.sum(left * right, axis=-1)
    result[active] = np.degrees(np.arctan2(cross_length, dot))
    return result


def _statistics(values: NDArray[np.float64]) -> dict[str, int | float | None]:
    count = int(values.size)
    if count == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "rmse": None, "max": None}
    return {
        "count": count,
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "max": float(np.max(values)),
    }


def prediction_metrics(
    estimate: object,
    truth: object,
    *,
    truth_valid: object | None = None,
    estimate_valid: object | None = None,
    boundary_mask: object | None = None,
    common_valid: object | None = None,
) -> dict[str, object]:
    """Summarize one prediction without concealing rejected observations.

    Coverage uses the number of geometrically valid truth pixels as denominator.
    ``individual`` evaluates that method's accepted pixels. ``common`` evaluates
    exactly the supplied common mask, or is None when no shared mask was supplied.
    A common mask containing an invalid truth/prediction raises ValueError rather
    than silently changing the comparison population for a particular method.
    """
    if hasattr(estimate, "normals") and hasattr(estimate, "valid"):
        if estimate_valid is None:
            estimate_valid = estimate.valid
        estimate = estimate.normals
    estimated = _normal_array(estimate, "estimate")
    reference = _normal_array(truth, "truth")
    if estimated.shape != reference.shape:
        raise ValueError("estimate and truth must have equal shapes")
    _, truth_ok = _unit_normals(reference)
    _, predicted_ok = _unit_normals(estimated)
    if truth_valid is not None:
        truth_ok &= _mask(truth_valid, truth_ok.shape, "truth_valid")
    if estimate_valid is not None:
        predicted_ok &= _mask(estimate_valid, truth_ok.shape, "estimate_valid")
    accepted = truth_ok & predicted_ok
    boundary = (
        np.zeros(truth_ok.shape, dtype=bool)
        if boundary_mask is None
        else _mask(boundary_mask, truth_ok.shape, "boundary_mask")
    )
    common = None if common_valid is None else _mask(common_valid, truth_ok.shape, "common_valid")
    if common is not None and np.any(common & ~accepted):
        raise ValueError("common_valid includes invalid truth or prediction pixels")
    errors = angular_error_degrees(estimated, reference, accepted)
    regions = {
        "all": np.ones(truth_ok.shape, dtype=bool),
        "boundary": boundary,
        "interior": ~boundary,
    }
    individual_statistics: dict[str, object] = {}
    common_statistics: dict[str, object] | None = {} if common is not None else None
    populations: dict[str, object] = {}
    for name, region in regions.items():
        total = int(np.count_nonzero(truth_ok & region))
        accepted_count = int(np.count_nonzero(accepted & region))
        populations[name] = {
            "truth_count": total,
            "prediction_count": accepted_count,
            "missing_count": total - accepted_count,
            "coverage": accepted_count / total if total else None,
        }
        individual_statistics[name] = _statistics(errors[accepted & region])
        if common_statistics is not None:
            common_statistics[name] = _statistics(errors[common & region])
    return {
        **populations["all"],
        "angle_unit": "degree",
        "individual": individual_statistics,
        "common": common_statistics,
        "regions": populations,
    }
