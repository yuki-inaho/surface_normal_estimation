"""Named standard settings shared by the public API and the synthetic comparison."""

from collections.abc import Iterable

from .methods import CrossProduct, DepthDerivative, Method, RadiusPCA, ThreeFilters, WeightedPatch
from .models import EstimatorConfig

# Stable configuration-file key, display name, immutable settings.
_PRESETS: dict[str, tuple[str, Method]] = {
    "wls-uniform": ("WLS uniform", WeightedPatch(EstimatorConfig(radius=4, spatial_sigma=None))),
    "wls-gaussian": ("WLS Gaussian", WeightedPatch()),
    "wls-path": ("WLS path DP", WeightedPatch(EstimatorConfig(path_sigma=0.025))),
    "3f2n": ("3F2N", ThreeFilters()),
    "3f2n+": ("3F2N+ curvature", ThreeFilters("3f2n+")),
    "3f2n+corr": ("3F2N+ correlation", ThreeFilters("3f2n+corr")),
    "3f2n+ddm": ("3F2N+ DDM", ThreeFilters("3f2n+ddm")),
    "d2nt": ("D2NT", DepthDerivative()),
    "d2nt-dag": ("D2NT DAG", DepthDerivative(dag_tau_m=0.01)),
    "cross-product": ("Cross product", CrossProduct()),
    "radius-pca": ("Radius PCA 25 mm", RadiusPCA()),
}


def available_modes() -> tuple[str, ...]:
    """Return built-in mode names in display order."""
    return tuple(_PRESETS)


def get_method(mode: str) -> Method:
    """Look up the immutable default settings for a built-in mode."""
    return _preset(mode)[1]


def _preset(mode: str) -> tuple[str, Method]:
    try:
        return _PRESETS[mode]
    except KeyError:
        raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(_PRESETS)}") from None


def demo_methods(modes: Iterable[str] | None = None) -> dict[str, Method]:
    """Build the labelled comparison selection from the same named configurations."""
    if modes is None:
        return dict(_PRESETS.values())
    if isinstance(modes, str):
        modes = (modes,)
    selected = dict(_preset(mode) for mode in modes)
    if not selected:
        raise ValueError("select at least one estimation mode")
    return selected
