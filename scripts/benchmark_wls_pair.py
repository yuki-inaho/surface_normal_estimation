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
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def run_block(package, baseline, block, workspace, reps):
    sys.path.insert(0, str(package))
    from depth_normals import Estimator, EstimatorConfig, WeightedPatch, _native, build_info
    from depth_normals.demo import noisy_step
    from depth_normals.synthetic import plane_scene

    native = Path(_native.__file__).resolve()
    if not native.is_relative_to(package):
        raise RuntimeError(f"Loaded {native} outside {package}")
    rows = {}
    for size, shape in (("QVGA", (240, 320)), ("VGA", (480, 640))):
        for scene in (plane_scene(shape), noisy_step(shape)):
            for method, sigma in (("uniform", None), ("gaussian", 2.0)):
                for threads in (4, 8):
                    key = f"{size}_{scene.name}_{method}_{threads}"
                    engine = Estimator(
                        scene.camera,
                        WeightedPatch(EstimatorConfig(radius=4, spatial_sigma=sigma)),
                        threads=threads,
                    )
                    for _ in range(2):
                        engine.estimate(scene.depth)
                    samples, faults = [], []
                    for _ in range(reps):
                        before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
                        start = perf_counter_ns()
                        result = engine.estimate(scene.depth)
                        samples.append((perf_counter_ns() - start) / 1e6)
                        faults.append(resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before)
                        del result
                    row = {
                        "samples_ms": samples,
                        "minor_faults": faults,
                        "depth_sha256": hashlib.sha256(scene.depth.tobytes()).hexdigest(),
                    }
                    if block < 2:
                        result = engine.estimate(scene.depth)
                        diagnostics = {}
                        for field in (
                            "status",
                            "normals",
                            "gradients",
                            "inverse_depth",
                            "condition",
                            "effective_samples",
                            "weight_sum",
                            "residual_rms",
                        ):
                            value = getattr(result.patch, field)
                            path = workspace / f"{key}_{field}.npy"
                            if baseline:
                                np.save(path, value)
                            else:
                                old = np.load(path, mmap_mode="r")
                                if field == "status":
                                    np.testing.assert_array_equal(value, old)
                                else:
                                    atol, rtol = (1e-8, 0) if field == "normals" else (1e-11, 1e-11)
                                    if field == "residual_rms":
                                        atol, rtol = 1e-10, 1e-7
                                    np.testing.assert_allclose(value, old, rtol=rtol, atol=atol)
                                diagnostics[field] = float(
                                    np.nanmax(np.abs(old.astype(np.float64) - value))
                                )
                        if not baseline:
                            row["max_abs_difference"] = diagnostics
                    rows[key] = row
    return {
        "build": build_info(),
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "load_avg": os.getloadavg(),
        "rows": rows,
    }


def compare(args):
    env = {
        **os.environ,
        "OMP_PLACES": "cores",
        "OMP_PROC_BIND": "close",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join(site.getsitepackages()),
    }
    runs = []
    order = ["before", "after", "after", "before"]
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
                    str(block),
                    scratch,
                    str(args.repeats),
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
        }
        for variant in ("before", "after"):
            blocks = [run["rows"][key] for label, run in zip(order, runs) if label == variant]
            assert all(block["depth_sha256"] == item["depth_sha256"] for block in blocks)
            samples = [s for block in blocks for s in block["samples_ms"]]
            faults = [s for block in blocks for s in block["minor_faults"]]
            item[variant] = {
                "p50_ms": median(samples),
                "p95_ms": float(np.percentile(samples, 95)),
                "minor_faults_p50": median(faults),
                "samples_ms": samples,
                "minor_faults": faults,
            }
        item["p50_change_pct"] = 100 * (item["after"]["p50_ms"] / item["before"]["p50_ms"] - 1)
        cases[key] = item
    report = {
        "scope": "public Estimator.estimate, input preparation, allocation and native computation",
        "cpu": platform.processor(),
        "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "OMP_PLACES": "cores",
        "OMP_PROC_BIND": "close",
        "OPENBLAS_NUM_THREADS": 1,
        "order": order,
        "warmups": 2,
        "repeats_per_block": args.repeats,
        "block_load_avg": [r["load_avg"] for r in runs],
        "builds": {v: {k: r[k] for k in ("build", "native_sha256")} for v, r in zip(order, runs)},
        "cases": cases,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(
            json.dumps(
                run_block(
                    Path(sys.argv[2]),
                    sys.argv[3] == "before",
                    int(sys.argv[4]),
                    Path(sys.argv[5]),
                    int(sys.argv[6]),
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
        args = parser.parse_args()
        if args.repeats < 10:
            parser.error("at least 10 samples per block are needed for the two-block p95")
        compare(args)
