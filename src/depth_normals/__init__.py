"""Surface normals for rectified, calibrated depth images."""

from ._patch import build_info
from .api import Estimator, estimate
from .methods import (
    CrossProduct,
    DepthDerivative,
    EstimationKernel,
    EstimationMethod,
    Method,
    RadiusPCA,
    ThreeFilters,
    WeightedPatch,
)
from .models import Camera, Estimate, EstimatorConfig, NormalResult, Status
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
