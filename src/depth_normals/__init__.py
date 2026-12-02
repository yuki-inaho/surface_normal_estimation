"""Surface normals for rectified, calibrated depth images."""

from ._patch import build_info
from .api import (
    CrossProduct,
    DepthDerivative,
    Estimate,
    Estimator,
    Method,
    RadiusPCA,
    ThreeFilters,
    WeightedPatch,
    estimate,
)
from .methods import EstimationKernel, EstimationMethod
from .models import Camera, EstimatorConfig, NormalResult, Status
from .presets import available_modes, get_method

__all__ = [
    "Camera",
    "CrossProduct",
    "DepthDerivative",
    "Estimate",
    "EstimationKernel",
    "EstimationMethod",
    "Estimator",
    "EstimatorConfig",
    "Method",
    "NormalResult",
    "RadiusPCA",
    "Status",
    "ThreeFilters",
    "WeightedPatch",
    "available_modes",
    "build_info",
    "get_method",
    "estimate",
]
