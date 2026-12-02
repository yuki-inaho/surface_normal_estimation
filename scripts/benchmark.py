"""Time the shipping API on fixed, same-FOV synthetic VGA and QVGA fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from depth_normals import Estimate, Estimator, RadiusPCA, WeightedPatch, available_modes, build_info
from depth_normals.demo import demo_methods, noisy_step
from depth_normals.synthetic import plane_scene

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"VGA": (480, 640), "QVGA": (240, 320)}
LIMITS_MS = {
    "VGA": {"WLS uniform": 33.3, "3F2N": 33.3, "Radius PCA 25 mm": 100.0},
    "QVGA": {"WLS uniform": 16.7, "3F2N": 16.7, "Radius PCA 25 mm": 30.0},
}


def measure(
    engine: Estimator, depth: np.ndarray, repeats: int, warmups: int
) -> tuple[dict[str, object], Estimate]:
    for _ in range(warmups):
        engine.estimate(depth)
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        prediction = engine.estimate(depth)
        samples.append((perf_counter_ns() - start) / 1e6)
        del prediction
    result = engine.estimate(depth)
    return {
        "p50_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "samples_ms": samples,
        "valid_pixels": int(result.valid.sum()),
        "normals_sha256": hashlib.sha256(result.normals.tobytes()).hexdigest(),
        "status_sha256": hashlib.sha256(result.status.tobytes()).hexdigest(),
    }, result


def parity(a: Estimate, b: Estimate) -> dict[str, object]:
    if not np.array_equal(a.status, b.status):
        raise RuntimeError("comparable kernels disagree on status")
    np.testing.assert_allclose(a.normals, b.normals, rtol=0, atol=1e-8, equal_nan=True)
    if a.support_count is not None:
        np.testing.assert_array_equal(a.support_count, b.support_count)
        np.testing.assert_allclose(a.planarity, b.planarity, rtol=0, atol=1e-8, equal_nan=True)
    shared = a.valid & b.valid
    delta = np.abs(a.normals[shared] - b.normals[shared])
    return {
        "status_equal": True,
        "shared_valid": int(shared.sum()),
        "max_component_difference": float(delta.max(initial=0)),
    }


def source_hashes() -> dict[str, str]:
    paths = [ROOT / "CMakeLists.txt", Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for section, suffixes in [
        ("src/depth_normals", {".py"}),
        ("cpp", {".cpp", ".h", ".hpp", ".inc"}),
    ]:
        paths.extend(path for path in (ROOT / section).rglob("*") if path.suffix in suffixes)
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/benchmark.json")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=available_modes(),
        help="time selected presets; the full run also includes 50 mm PCA",
    )
    parser.add_argument(
        "--gate-stat",
        choices=("p50", "p95"),
        default="p50",
        help="statistic checked against per-method latency limits",
    )
    args = parser.parse_args()
    if not 2 <= args.threads <= 4 or args.repeats < 5 or args.warmups < 2:
        parser.error("the benchmark requires 2–4 threads, ≥5 repeats and ≥2 warm-ups")
    if args.gate_stat == "p95" and args.repeats < 100:
        parser.error("p95 gating requires at least 100 timed samples per condition")
    info = build_info()
    if not info.get("native_available"):
        parser.error("install the native extension using docs/installation.md")
    if not info.get("openmp"):
        parser.error("this multi-thread benchmark requires an OpenMP build")
    from depth_normals import _native

    sources = source_hashes()
    native_hash = hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest()
    initial_load = os.getloadavg() if hasattr(os, "getloadavg") else None
    metric = f"{args.gate_stat}_ms"
    methods = demo_methods(args.modes)
    if args.modes is None:
        methods["Radius PCA 50 mm"] = RadiusPCA(0.05)
    results, checks = [], []
    for size, shape in SIZES.items():
        for scene in (plane_scene(shape), noisy_step(shape)):
            comparisons = {}
            for name, method in methods.items():
                row = {
                    "size": size,
                    "shape_hw": list(shape),
                    "scene": scene.name,
                    "camera": asdict(scene.camera),
                    "scene_parameters": scene.metadata,
                    "depth_sha256": hashlib.sha256(scene.depth.tobytes()).hexdigest(),
                    "method": name,
                    "method_settings": asdict(method),
                    "threads": args.threads,
                }
                parallel, output = measure(
                    Estimator(scene.camera, method, threads=args.threads),
                    scene.depth,
                    args.repeats,
                    args.warmups,
                )
                results.append({**row, **parallel})
                if name in LIMITS_MS[size]:
                    limit = LIMITS_MS[size][name]
                    checks.append(
                        {
                            "size": size,
                            "scene": scene.name,
                            "method": name,
                            "limit_ms": limit,
                            metric: parallel[metric],
                            "passed": parallel[metric] <= limit,
                        }
                    )
                if name in ("WLS uniform", "WLS Gaussian"):
                    assert isinstance(method, WeightedPatch)
                    serial, direct = measure(
                        Estimator(
                            scene.camera, replace(method, kernel="direct"), threads=args.threads
                        ),
                        scene.depth,
                        args.repeats,
                        args.warmups,
                    )
                    results.append(
                        {
                            **row,
                            **serial,
                            "method": f"{name} direct",
                            "method_settings": asdict(replace(method, kernel="direct")),
                        }
                    )
                    comparisons[name] = parity(direct, output)
                if name == "Radius PCA 25 mm":
                    assert isinstance(method, RadiusPCA)
                    scalar_method = replace(method, kernel="scalar")
                    scalar, reference = measure(
                        Estimator(scene.camera, scalar_method, threads=args.threads),
                        scene.depth,
                        args.repeats,
                        args.warmups,
                    )
                    results.append(
                        {
                            **row,
                            **scalar,
                            "method": "Radius PCA 25 mm scalar",
                            "method_settings": asdict(scalar_method),
                        }
                    )
                    comparisons["Radius PCA auto vs scalar"] = parity(reference, output)
                if name in ("WLS uniform", "3F2N", "Radius PCA 25 mm"):
                    serial, reference = measure(
                        Estimator(scene.camera, method),
                        scene.depth,
                        args.repeats,
                        args.warmups,
                    )
                    results.append({**row, **serial, "threads": 1})
                    comparisons[f"{name} 1/{args.threads} threads"] = parity(reference, output)
            print(size, scene.name, "done", flush=True)
            for name, check in comparisons.items():
                checks.append(
                    {"size": size, "scene": scene.name, "comparison": name, **check, "passed": True}
                )
    data = {
        "schema_version": 1,
        "scope": "Estimator.estimate incl. input validation, allocation and native compute; no I/O",
        "repeats": args.repeats,
        "warmups": args.warmups,
        "gate_stat": args.gate_stat,
        "results": results,
        "checks": checks,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cpu": platform.processor(),
            "cpu_count": os.cpu_count(),
            "native": info,
        },
        "source_sha256": sources,
        "native_binary_sha256": native_hash,
    }
    if initial_load is not None:
        data["host_load_1_5_15min"] = {"before": initial_load, "after": os.getloadavg()}
    if hasattr(os, "sched_getaffinity"):
        data["environment"]["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        data["environment"]["cpu_model"] = next(
            (
                line.partition(":")[2].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    failures = [x for x in checks if not x["passed"]]
    if failures:
        print(*failures, sep="\n", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
