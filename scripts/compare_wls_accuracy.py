"""Compare WLS full and compact outputs against an independently installed baseline.

Run with NumPy and a wheel unpacked into each of BEFORE and AFTER:
  python scripts/compare_wls_accuracy.py reference --install BEFORE --reference CACHE
  python scripts/compare_wls_accuracy.py compare --install AFTER --reference CACHE --out report.json
The reference cache requires about 2 GiB. Input scenes are regenerated with fixed seeds.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

CHANNELS = (
    "normal_x",
    "normal_y",
    "normal_z",
    "gradient_u",
    "gradient_v",
    "inverse_depth",
    "condition",
    "effective_samples",
    "residual_rms",
    "weight_sum",
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fixtures():
    from depth_normals import Camera
    from depth_normals.demo import demo_scenes

    scenes = {scene.name: scene for scene in demo_scenes((480, 640))}
    camera = scenes["plane"].camera
    depths = {name: scene.depth for name, scene in scenes.items()}
    rng = np.random.default_rng(5)
    qvga = depths["noisy_missing_step"][::2, ::2].copy()
    qvga[rng.random(qvga.shape) < 0.2] = np.nan
    depths["qvga_holes"] = qvga
    depths["vga_mm"] = np.round(depths["noisy_missing_step"] * 1000) / 1000
    q_camera = Camera(camera.fx / 2, camera.fy / 2, (camera.cx - 0.5) / 2, (camera.cy - 0.5) / 2)
    confidence = rng.uniform(0.2, 1.0, depths["noisy_plane"].shape)
    mask = rng.random(depths["noisy_plane"].shape) > 0.05
    return depths, camera, q_camera, {"confidence": confidence, "mask": mask}


def cases():
    for scene in (
        "plane",
        "noisy_plane",
        "noisy_missing_step",
        "step",
        "sphere",
        "vga_mm",
        "qvga_holes",
    ):
        for radius, sigma in ((1, None), (4, None), (12, None), (2, 1.5), (4, 2.0)):
            for threads in (1, 4):
                yield scene, {"radius": radius, "spatial_sigma": sigma}, threads, "optimized", ()
        for radius, sigma in ((4, None), (2, 1.5)):
            yield scene, {"radius": radius, "spatial_sigma": sigma}, 4, "direct", ()
    for scene in ("noisy_plane", "noisy_missing_step"):
        yield scene, {"radius": 3, "spatial_sigma": None, "range_sigma": 0.01}, 4, "optimized", ()
        yield scene, {"radius": 3, "spatial_sigma": 1.5, "path_sigma": 0.025}, 4, "optimized", ()
        yield scene, {"radius": 4, "spatial_sigma": None}, 4, "optimized", ("confidence",)
        yield scene, {"radius": 4, "spatial_sigma": None}, 4, "optimized", ("mask",)
        yield scene, {"radius": 2, "spatial_sigma": 1.5}, 4, "optimized", ("mask", "confidence")


def full_channels(result):
    patch = result.patch
    return np.concatenate(
        (
            result.normals,
            patch.gradients,
            patch.inverse_depth[..., None],
            patch.condition[..., None],
            patch.effective_samples[..., None],
            patch.residual_rms[..., None],
            patch.weight_sum[..., None],
        ),
        axis=-1,
    )


def empty_channel():
    return {
        "nan_mismatches": 0,
        "positive_inf_mismatches": 0,
        "negative_inf_mismatches": 0,
        "finite_values_outside_tolerance": 0,
        "max_abs_all_finite": 0.0,
        "max_abs_ok": 0.0,
        "max_abs_ok_case": None,
        "max_case_scale_ratio_ok": 0.0,
        "worst_ratio_case": None,
    }


def tolerance(channel, dtype):
    if channel.startswith("normal_"):
        return (4e-8 if dtype == np.float32 else 1e-8), 0.0
    return (1e-10, 1e-7) if channel == "residual_rms" else (1e-11, 1e-11)


def update(summary, reference_channels, actual, status, expected_status, case):
    mismatches = int(np.count_nonzero(status != expected_status))
    summary["status_mismatches"] += mismatches
    if mismatches:
        summary["status_mismatch_cases"].append(case)
    valid = expected_status == 0
    # Compare contiguous channel planes because every pixel is visited by several metrics.
    observed_channels = np.ascontiguousarray(np.moveaxis(actual, -1, 0))
    for index, (name, stats) in enumerate(summary["channels"].items()):
        a = reference_channels[index]
        b = observed_channels[index]
        for check, field in (
            (np.isnan, "nan"),
            (np.isposinf, "positive_inf"),
            (np.isneginf, "negative_inf"),
        ):
            stats[f"{field}_mismatches"] += int(np.count_nonzero(check(a) != check(b)))
        finite = np.isfinite(a) & np.isfinite(b)
        delta = np.zeros(a.shape, dtype=np.float64)
        np.subtract(b, a, out=delta, where=finite)
        np.abs(delta, out=delta)
        atol, rtol = tolerance(name, actual.dtype)
        limit = atol + rtol * np.abs(a) if rtol else atol
        stats["finite_values_outside_tolerance"] += int(np.count_nonzero(finite & (delta > limit)))
        stats["max_abs_all_finite"] = max(stats["max_abs_all_finite"], float(delta.max()))
        ok = valid & finite
        error = float(np.max(delta, where=ok, initial=0))
        if stats["max_abs_ok_case"] is None or error > stats["max_abs_ok"]:
            stats.update(max_abs_ok=error, max_abs_ok_case=case)
        scale = float(np.max(np.abs(a), where=ok, initial=0))
        ratio = error / (scale or 1.0)
        if stats["worst_ratio_case"] is None or ratio > stats["max_case_scale_ratio_ok"]:
            stats.update(
                max_case_scale_ratio_ok=ratio,
                worst_ratio_case=case,
                worst_ratio_max_abs=error,
                worst_ratio_baseline_scale=scale,
            )


def build_metadata(install):
    import depth_normals
    from depth_normals import _native, build_info

    if not all(
        Path(module.__file__).resolve().is_relative_to(install)
        for module in (depth_normals, _native)
    ):
        raise RuntimeError("package or native extension was imported outside --install")
    source = Path(depth_normals.__file__).parent
    (distribution,) = importlib.metadata.distributions(
        name="depth-surface-normals", path=[str(install)]
    )
    return {
        "version": distribution.version,
        "native_sha256": hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        "python_source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob("*.py"))
        },
        "build": build_info(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def run(args):
    install = args.install.resolve()
    sys.path.insert(0, str(install))
    build = build_metadata(install)
    from depth_normals import Estimator, EstimatorConfig, WeightedPatch

    depths, camera, q_camera, extras = fixtures()
    inputs = {
        "vga_camera": asdict(camera),
        "qvga_camera": asdict(q_camera),
        "arrays": {
            name: {"shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
            for name, a in {**depths, **extras}.items()
        },
        "cases": [
            {"scene": sc, "config": cfg, "threads": th, "kernel": kernel, "extras": list(ext)}
            for sc, cfg, th, kernel, ext in cases()
        ],
    }
    manifest = args.reference / "reference.json"
    save = args.mode == "reference"
    if save:
        args.reference.mkdir(parents=True, exist_ok=True)
    else:
        baseline = json.loads(manifest.read_text(encoding="utf-8"))
        if inputs != baseline["inputs"]:
            raise ValueError(
                "input arrays, calibration or case definitions differ from the reference"
            )
    results = {
        name: {
            "status_mismatches": 0,
            "status_mismatch_cases": [],
            "channels": {ch: empty_channel() for ch in channels},
        }
        for name, channels in (
            ("full_float64", CHANNELS),
            ("compact_float32", CHANNELS[:3]),
            ("compact_float64", CHANNELS[:3]),
        )
    }
    pixels = valid_pixels = 0
    for i, (scene, config, threads, kernel, fields) in enumerate(cases()):
        key = f"{i:03d}"
        depth = depths[scene]
        cam = q_camera if scene == "qvga_holes" else camera
        method = WeightedPatch(EstimatorConfig(**config), kernel=kernel)
        kwargs = {field: extras[field] for field in fields}
        full = Estimator(cam, method, threads=threads).estimate(depth, **kwargs)
        values = full_channels(full)
        paths = [args.reference / f"{key}_{suffix}.npy" for suffix in ("v", "s")]
        if save:
            for path, arr in zip(paths, (values, full.status)):
                if args.verify_existing:
                    np.testing.assert_array_equal(np.load(path, mmap_mode="r"), arr, strict=True)
                else:
                    np.save(path, arr)
            continue
        expected, status = (np.load(path, mmap_mode="r") for path in paths)
        if expected.shape != values.shape or status.shape != full.status.shape:
            raise ValueError(f"incorrect reference shape in case {key}")
        reference_channels = np.ascontiguousarray(np.moveaxis(expected, -1, 0))
        pixels += status.size
        valid_pixels += int(np.count_nonzero(status == 0))
        update(results["full_float64"], reference_channels, values, full.status, status, i)
        compact = Estimator(cam, replace(method, diagnostics=False), threads=threads)
        for dtype in (np.float32, np.float64):
            buffer = None if dtype == np.float32 else np.empty((*depth.shape, 3), dtype=dtype)
            frame = compact.estimate(depth, out=buffer, **kwargs)
            if frame.normals.dtype != dtype or (buffer is not None and frame.normals is not buffer):
                raise ValueError("incorrect compact output dtype or buffer ownership")
            update(
                results[f"compact_{np.dtype(dtype).name}"],
                reference_channels,
                frame.normals,
                frame.status,
                status,
                i,
            )
    if save:
        write_json(manifest, {"build": build, "inputs": inputs})
        return
    passed = all(
        not group["status_mismatches"]
        and all(
            not sum(
                s[k]
                for k in (
                    "nan_mismatches",
                    "positive_inf_mismatches",
                    "negative_inf_mismatches",
                    "finite_values_outside_tolerance",
                )
            )
            for s in group["channels"].values()
        )
        for group in results.values()
    )
    write_json(
        args.out,
        {
            "case_count": len(inputs["cases"]),
            "pixel_case_count": pixels,
            "baseline_ok_pixel_case_count": valid_pixels,
            "reference": baseline["build"],
            "candidate": build,
            "inputs": inputs,
            "metric": "Case indices are zero based. OK uses baseline status == 0. Per-case scale ratio is max absolute finite difference divided by max absolute finite reference for that channel on OK pixels (denominator 1 when zero). All-finite, nonfinite and tolerance counts also cover invalid-status pixels.",
            "tolerances": {
                "test": "abs(error) <= atol + rtol * abs(reference)",
                "normal_float64": [1e-8, 0.0],
                "normal_float32": [4e-8, 0.0],
                "residual_rms": [1e-10, 1e-7],
                "other_diagnostics": [1e-11, 1e-11],
            },
            "results": results,
            "passed": passed,
        },
    )
    if not passed:
        raise SystemExit("one or more parity checks failed; see the report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("reference", "compare"))
    parser.add_argument(
        "--install",
        type=Path,
        required=True,
        help="installed wheel directory containing depth_normals/",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="directory containing the reference .npy files",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="verify an existing reference against the baseline build",
    )
    parser.add_argument("--out", type=Path, help="JSON report written in compare mode")
    args = parser.parse_args()
    if args.mode == "compare" and (args.out is None or args.verify_existing):
        parser.error("compare requires --out and does not accept --verify-existing")
    run(args)
