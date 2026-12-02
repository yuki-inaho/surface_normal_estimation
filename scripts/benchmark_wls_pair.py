"""Compare two installed WLS packages on fixed synthetic images (Linux CPU)."""

import argparse
import hashlib
import json
import os
import platform
import resource
import site
import subprocess
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

DIAGNOSTICS = (
    "gradients",
    "inverse_depth",
    "condition",
    "effective_samples",
    "weight_sum",
    "residual_rms",
)


def compare_output(result, workspace, key, variant):
    fields = {"normals": result.normals, "status": result.status}
    if result.patch is not None:
        fields.update({name: getattr(result.patch, name) for name in DIAGNOSTICS})
    differences = {}
    for name, value in fields.items():
        path = workspace / f"{key}_{name}.npy"
        if variant == "before":
            np.save(path, value)
            continue
        old = np.load(path, mmap_mode="r")
        if name == "status":
            np.testing.assert_array_equal(value, old)
        else:
            atol, rtol = 1e-11, 1e-11
            if name == "normals":
                atol = 4e-8 if value.dtype == np.float32 else 1e-8
                rtol = 0
            elif name == "residual_rms":
                atol, rtol = 1e-10, 1e-7
            np.testing.assert_allclose(value, old, rtol=rtol, atol=atol, equal_nan=True)
        differences[name] = float(np.nanmax(np.abs(old.astype(np.float64) - value)))
    return differences


def run_block(package, variant, first, workspace, settings):
    sys.path.insert(0, str(package))
    from depth_normals import Estimator, EstimatorConfig, WeightedPatch, _native, build_info
    from depth_normals.demo import noisy_step
    from depth_normals.synthetic import plane_scene

    info = build_info()
    native = Path(_native.__file__).resolve()
    if not native.is_relative_to(package) or not info.get("openmp"):
        raise RuntimeError(f"Expected an OpenMP extension from {package}, got {native} {info}")
    compact = variant in ("after_normals", "after_normals_out")
    load_before = os.getloadavg()
    rows = {}
    for size, shape in (("QVGA", (240, 320)), ("VGA", (480, 640))):
        for scene in (plane_scene(shape), noisy_step(shape)):
            for method in settings["weights"]:
                config = EstimatorConfig(
                    radius=4, spatial_sigma=2.0 if method == "gaussian" else None
                )
                patch = (
                    WeightedPatch(config, diagnostics=False) if compact else WeightedPatch(config)
                )
                out = np.empty((*shape, 3), np.float32) if variant == "after_normals_out" else None
                kwargs = {"out": out} if out is not None else {}
                for threads in settings["threads"]:
                    key = f"{size}_{scene.name}_{method}_{threads}"
                    engine = Estimator(scene.camera, patch, threads=threads)
                    for _ in range(settings["warmups"]):
                        engine.estimate(scene.depth, **kwargs)
                    samples, cpu_samples, faults = [], [], []
                    for _ in range(settings["repeats"]):
                        before = resource.getrusage(resource.RUSAGE_SELF)
                        start = perf_counter_ns()
                        result = engine.estimate(scene.depth, **kwargs)
                        samples.append((perf_counter_ns() - start) / 1e6)
                        after = resource.getrusage(resource.RUSAGE_SELF)
                        faults.append(after.ru_minflt - before.ru_minflt)
                        cpu_seconds = (after.ru_utime - before.ru_utime) + (
                            after.ru_stime - before.ru_stime
                        )
                        cpu_samples.append(cpu_seconds * 1000)
                        del result
                    row = {
                        "samples_ms": samples,
                        "process_cpu_samples_ms": cpu_samples,
                        "minor_faults": faults,
                        "depth_sha256": hashlib.sha256(scene.depth.tobytes()).hexdigest(),
                    }
                    if first:
                        result = engine.estimate(scene.depth, **kwargs)
                        if (result.patch is None) != compact:
                            raise RuntimeError(f"Unexpected diagnostic result from {variant}")
                        if out is not None and not np.shares_memory(result.normals, out):
                            raise RuntimeError("estimate did not return the supplied output buffer")
                        row["max_abs_difference"] = compare_output(result, workspace, key, variant)
                        row["normal_dtype"] = result.normals.dtype.name
                        row["valid_pixels"] = int(result.valid.sum())
                        row["pixels"] = int(result.status.size)
                        del result
                    rows[key] = row
    python_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(native.parent.glob("*.py"))
    }
    version = next(
        (
            d.version
            for d in distributions(path=[str(package)])
            if d.name == "depth-surface-normals"
        ),
        None,
    )
    return {
        "version": version,
        "build": info,
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "python_source_sha256": python_hashes,
        "load_before": load_before,
        "load_avg": os.getloadavg(),
        "rows": rows,
    }


def compare(args):
    env = {
        **os.environ,
        "OMP_PLACES": "cores",
        "OMP_PROC_BIND": "close",
        "OMP_DYNAMIC": "FALSE",
        "OMP_THREAD_LIMIT": str(max(args.threads)),
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join(site.getsitepackages()),
    }
    if args.wait_policy:
        env["OMP_WAIT_POLICY"] = args.wait_policy
    runs = []
    variants = ["before", "after"]
    if args.normals_only:
        variants.extend(["after_normals", "after_normals_out"])
    order = variants + variants[::-1]
    settings = {key: getattr(args, key) for key in ("weights", "threads", "repeats", "warmups")}
    with tempfile.TemporaryDirectory(prefix="wls-pair-") as scratch:
        for block, variant in enumerate(order):
            path = args.before if variant == "before" else args.after
            raw = subprocess.check_output(
                [
                    sys.executable,
                    "-S",
                    __file__,
                    "--worker",
                    str(path.resolve()),
                    variant,
                    str(int(block < len(variants))),
                    scratch,
                    json.dumps(settings),
                ],
                env=env,
            )
            runs.append(json.loads(raw))
            print(f"Completed {block + 1}/{len(order)} {variant}", flush=True)
    cases = {}
    for key, row in runs[0]["rows"].items():
        item = {
            "depth_sha256": row["depth_sha256"],
            "max_abs_difference": runs[1]["rows"][key]["max_abs_difference"],
            "valid_pixels": row["valid_pixels"],
            "pixels": row["pixels"],
        }
        for index, variant in enumerate(variants):
            blocks = [run["rows"][key] for label, run in zip(order, runs) if label == variant]
            assert all(block["depth_sha256"] == item["depth_sha256"] for block in blocks)
            samples = [s for block in blocks for s in block["samples_ms"]]
            faults = [s for block in blocks for s in block["minor_faults"]]
            cpu_samples = [s for block in blocks for s in block["process_cpu_samples_ms"]]
            item[variant] = {
                "p50_ms": median(samples),
                "p95_ms": float(np.percentile(samples, 95)),
                "minor_faults_p50": median(faults),
                "process_cpu_p50_ms": median(cpu_samples),
                "process_cpu_samples_ms": [round(s, 6) for s in cpu_samples],
                "samples_ms": samples,
                "minor_faults": faults,
                "output_normals_dtype": runs[index]["rows"][key]["normal_dtype"],
            }
            if index:
                item[variant]["max_abs_difference_from_before"] = runs[index]["rows"][key][
                    "max_abs_difference"
                ]
        item["p50_change_pct"] = 100 * (item["after"]["p50_ms"] / item["before"]["p50_ms"] - 1)
        cases[key] = item
    report = {
        "scope": "public Estimator.estimate, input preparation, allocation and native computation",
        "cpu": next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        ),
        "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "OMP_PLACES": "cores",
        "OMP_PROC_BIND": "close",
        "OPENBLAS_NUM_THREADS": 1,
        "OMP_DYNAMIC": env["OMP_DYNAMIC"],
        "OMP_THREAD_LIMIT": env["OMP_THREAD_LIMIT"],
        "OMP_WAIT_POLICY": env.get("OMP_WAIT_POLICY"),
        "GOMP_SPINCOUNT": env.get("GOMP_SPINCOUNT"),
        "order": order,
        "warmups": args.warmups,
        "radius_pixels": 4,
        "threads": args.threads,
        "weights": args.weights,
        "repeats_per_block": args.repeats,
        "block_load_avg": [r["load_avg"] for r in runs],
        "block_load_avg_before": [r["load_before"] for r in runs],
        "builds": {
            v: {
                k: runs[i][k] for k in ("version", "build", "native_sha256", "python_source_sha256")
            }
            for i, v in enumerate(["before", "after"])
        },
        "cases": cases,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(
            json.dumps(
                run_block(
                    Path(sys.argv[2]),
                    sys.argv[3],
                    bool(int(sys.argv[4])),
                    Path(sys.argv[5]),
                    json.loads(sys.argv[6]),
                )
            )
        )
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--before",
            type=Path,
            required=True,
            help="directory containing baseline depth_normals/",
        )
        parser.add_argument(
            "--after",
            type=Path,
            required=True,
            help="directory containing candidate depth_normals/",
        )
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--repeats", type=int, default=15)
        parser.add_argument("--warmups", type=int, default=2)
        parser.add_argument(
            "--wait-policy", choices=("ACTIVE", "PASSIVE"), help="OpenMP worker wait policy"
        )
        parser.add_argument("--threads", type=int, nargs="+", default=[4, 8])
        parser.add_argument(
            "--weights", nargs="+", choices=("uniform", "gaussian"), default=["uniform", "gaussian"]
        )
        parser.add_argument(
            "--normals-only",
            action="store_true",
            help="also time candidate compact float32 output with and without a reusable array",
        )
        args = parser.parse_args()
        if args.warmups < 1 or min(args.threads) < 1:
            parser.error("warmups and thread counts must be positive")
        if args.repeats < 10:
            parser.error("at least 10 samples per block are needed for the two-block p95")
        compare(args)
