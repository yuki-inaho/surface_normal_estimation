"""Synthetic comparisons shared by the executable notebook and its HTML export."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from ._patch import build_info
from .api import Estimate, Method, estimate
from .metrics import angular_error_degrees, prediction_metrics
from .synthetic import SyntheticScene

EMPTY_COLOR = "#172637"
ERROR_LIMIT_DEG = 35
SCENE_TITLES = {
    "plane": "傾斜平面",
    "step": "傾斜の異なる二面の段差",
    "sphere": "球面",
    "noisy_plane": "雑音付き平面",
    "noisy_missing_step": "雑音・欠測付き段差",
}


@dataclass(frozen=True)
class Comparison:
    scene: SyntheticScene
    observed: NDArray[np.bool_]
    common: NDArray[np.bool_]
    methods: Mapping[str, Method]
    predictions: Mapping[str, Estimate]
    metrics: Mapping[str, dict[str, object]]


def compare(
    scene: SyntheticScene, methods: Mapping[str, Method], *, threads: int = 4
) -> Comparison:
    if not methods:
        raise ValueError("choose at least one method")
    observed = scene.truth_valid & np.isfinite(scene.depth) & (scene.depth > 0)
    predictions = {
        name: estimate(scene.depth, scene.camera, config, threads=threads)
        for name, config in methods.items()
    }
    common = observed.copy()
    for result in predictions.values():
        common &= result.valid
    metrics = {
        name: prediction_metrics(
            result,
            scene.truth_normals,
            truth_valid=observed,
            boundary_mask=scene.boundary_mask,
            common_valid=common,
        )
        for name, result in predictions.items()
    }
    return Comparison(scene, observed, common, dict(methods), predictions, metrics)


def _normal_rgb(normals: NDArray[np.float64], valid: NDArray[np.bool_]) -> NDArray[np.float64]:
    rgb = np.empty(normals.shape, dtype=np.float64)
    rgb[:] = (23 / 255, 38 / 255, 55 / 255)
    rgb[valid] = np.clip(0.5 + 0.5 * normals[valid], 0, 1)
    return rgb


def _figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), layout="constrained", facecolor="#f5f8fa")
    FigureCanvasAgg(fig)
    return fig


def _label(ax: Any, text: str) -> None:
    ax.set_title(text, fontweight="normal", color="#172637", fontsize=10)
    ax.set_axis_off()


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125, facecolor=fig.get_facecolor())
    fig.clear()


def plot_inputs(comparison: Comparison, path: Path) -> None:
    scene = comparison.scene
    fig = _figure(12, 3.0)
    depth, truth, support, common = fig.subplots(1, 4)
    image = depth.imshow(scene.depth, cmap="viridis", interpolation="nearest")
    fig.colorbar(image, ax=depth, shrink=0.67, label="Depth (m)")
    truth.imshow(_normal_rgb(scene.truth_normals, scene.truth_valid), interpolation="nearest")
    labels = np.zeros((*scene.depth.shape, 3), dtype=np.uint8)
    labels[:] = (23, 38, 55)
    labels[comparison.observed] = (73, 161, 157)
    labels[scene.boundary_mask & comparison.observed] = (249, 166, 85)
    support.imshow(labels, interpolation="nearest")
    common.imshow(comparison.common, vmin=0, vmax=1, cmap="gray", interpolation="nearest")
    _label(depth, "Observed optical depth")
    _label(truth, "Analytic normal (XYZ → RGB)")
    _label(support, f"Observed {comparison.observed.sum():,} px · boundary in orange")
    _label(common, f"Shared support {comparison.common.sum():,} px")
    _save(fig, path)


def plot_estimates(comparison: Comparison, path: Path) -> None:
    columns = min(4, len(comparison.predictions))
    rows = (len(comparison.predictions) + columns - 1) // columns
    fig = _figure(3.15 * columns, 3.8 * rows)
    axes = fig.subplots(2 * rows, columns, squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    heatmaps = []
    scale = None
    for i, (name, result) in enumerate(comparison.predictions.items()):
        group, column = divmod(i, columns)
        normals, error = axes[2 * group, column], axes[2 * group + 1, column]
        valid = comparison.observed & result.valid
        normals.imshow(_normal_rgb(result.normals, valid), interpolation="nearest")
        angle = angular_error_degrees(result.normals, comparison.scene.truth_normals, valid)
        scale = error.imshow(
            np.ma.masked_invalid(angle),
            vmin=0,
            vmax=ERROR_LIMIT_DEG,
            cmap="magma",
            interpolation="nearest",
        )
        scale.cmap.set_bad(EMPTY_COLOR)
        heatmaps.append(error)
        metric = comparison.metrics[name]
        count = metric["prediction_count"]
        coverage = metric["coverage"]
        percentage = f"{coverage:.1%}" if isinstance(coverage, float) else "—"
        _label(normals, name)
        _label(error, f"Angular error · {count:,} valid ({percentage})")
    if scale is not None:
        fig.colorbar(scale, ax=heatmaps, shrink=0.38, pad=0.02, extend="max", label="Error (°)")
    _save(fig, path)


def _format(value: float | None, decimals: int = 2) -> str:
    return "—" if value is None else f"{value:.{decimals}f}"


def metric_table(comparison: Comparison) -> str:
    return format_metric_table(comparison.metrics)


def format_metric_table(metrics: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        "| 方式 | 有効 / 観測 | 全域 p50° | 全域 p95° | 境界 有効 / 観測 | 境界 p50° | 内部 p50° | 共通支持 p50° |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metric in metrics.items():
        individual, common = metric["individual"], metric["common"]
        boundary = metric["regions"]["boundary"]
        lines.append(
            f"| {name} | {metric['prediction_count']:,} / {metric['truth_count']:,} "
            f"| {_format(individual['all']['median'])} | {_format(individual['all']['p95'])} "
            f"| {boundary['prediction_count']:,} / {boundary['truth_count']:,} "
            f"| {_format(individual['boundary']['median'])} "
            f"| {_format(individual['interior']['median'])} "
            f"| {_format(common['all']['median'])} |"
        )
    return "\n".join(lines)


def save_evaluation(comparisons: list[Comparison], path: Path, *, threads: int) -> None:
    records = []
    for comparison in comparisons:
        scene = comparison.scene
        records.append(
            {
                "name": scene.name,
                "shape_hw": list(scene.depth.shape),
                "camera": asdict(scene.camera),
                "scene_settings": scene.metadata,
                "depth_sha256": hashlib.sha256(scene.depth.tobytes()).hexdigest(),
                "truth_sha256": hashlib.sha256(scene.truth_normals.tobytes()).hexdigest(),
                "truth_pixels": int(scene.truth_valid.sum()),
                "observed_pixels": int(comparison.observed.sum()),
                "shared_valid_pixels": int(comparison.common.sum()),
                "predictions": {
                    name: {
                        "settings": asdict(comparison.methods[name]),
                        "metrics": metrics,
                        "status_counts": np.bincount(
                            comparison.predictions[name].status.ravel(), minlength=6
                        ).tolist(),
                    }
                    for name, metrics in comparison.metrics.items()
                },
            }
        )
    try:
        package_version = version("depth-surface-normals")
    except PackageNotFoundError:
        package_version = None
    receipt = {
        "schema_version": 1,
        "package_version": package_version,
        "build": build_info(),
        "domain": "analytic ground truth at valid input observations; count holes separately",
        "threads": threads,
        "scenes": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def plot_benchmarks(data: Mapping[str, Any], path: Path) -> None:
    records = data["results"]
    threads = max(row["threads"] for row in records)
    rows = [
        row
        for row in records
        if row["threads"] == threads and not row["method"].endswith((" direct", " scalar"))
    ]
    names = list(dict.fromkeys(row["method"] for row in rows))
    fig = _figure(12, 6.7)
    axes = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(names))
    palette = {
        "plane": ("#156e88", -0.14, "Tilted plane"),
        "noisy_missing_step": ("#c76736", 0.14, "Noisy step + holes"),
    }
    for size, ax in zip(("VGA", "QVGA"), axes, strict=True):
        for scene, (color, shift, label) in palette.items():
            lookup = {
                row["method"]: row for row in rows if row["size"] == size and row["scene"] == scene
            }
            median = np.array([lookup[name]["p50_ms"] for name in names])
            p95 = np.array([lookup[name]["p95_ms"] for name in names])
            ax.errorbar(
                median,
                y + shift,
                xerr=[np.zeros_like(median), p95 - median],
                fmt="o",
                color=color,
                markersize=4,
                capsize=2,
                label=label,
            )
        ax.set(
            yticks=y,
            yticklabels=names,
            xscale="log",
            xlabel="Median → p95 (ms per image)",
            title=size,
        )
        ax.grid(axis="x", which="both", color="#abc2cb", alpha=0.42)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.suptitle(f"End-to-end estimator runtime · {threads} requested threads", fontsize=14)
    _save(fig, path)
