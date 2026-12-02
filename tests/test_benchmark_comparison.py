"""Exercise the before/after CLI with deterministic timing data."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_benchmarks.py"


@pytest.fixture
def pair():
    row = {
        "size": "QVGA",
        "shape_hw": [240, 320],
        "scene": "plane",
        "method": "3F2N",
        "threads": 4,
        "depth_sha256": "123",
        "camera": {"fx": 320},
        "scene_parameters": {"kind": "plane"},
        "method_settings": {"variant": "3f2n"},
        "p50_ms": 5.0,
        "valid_pixels": 75000,
    }
    check = {"size": "QVGA", "scene": "plane", "method": "3F2N", "limit_ms": 16.7, "passed": True}
    report = {
        "schema_version": 1,
        "scope": "public API",
        "repeats": 7,
        "warmups": 2,
        "results": [row],
        "checks": [check],
        "environment": {"cpu_model": "example CPU", "native": {"build_type": "Release"}},
    }
    return report, deepcopy(report)


def run_cli(tmp_path, pair, *args):
    paths = [tmp_path / "before.json", tmp_path / "after.json"]
    for path, report in zip(paths, pair):
        path.write_text(json.dumps(report), encoding="utf-8")
    return subprocess.run([sys.executable, SCRIPT, *paths, *args], capture_output=True, text=True)


def test_signed_delta_and_optional_threshold(tmp_path, pair):
    pair[1]["results"][0]["p50_ms"] = 6.0
    pair[0]["source_sha256"] = {"cpp/core.cpp": "old"}
    pair[1]["source_sha256"] = {"cpp/core.cpp": "new"}
    result = run_cli(tmp_path, pair)
    assert result.returncode == 0, result.stderr
    assert "QVGA\tplane\t3F2N\t4\t5.000\t6.000\t+1.000\t+20.00" in result.stdout
    gated = run_cli(tmp_path, pair, "--max-regression-pct", "10")
    assert gated.returncode == 1
    assert "p50 regression" in gated.stderr


@pytest.mark.parametrize(
    ("field", "changed", "error"),
    [
        ("depth_sha256", "another input", "different depth_sha256"),
        ("method_settings", {}, "different method_settings"),
        ("threads", 2, "unmatched benchmark rows"),
    ],
)
def test_incompatible_result_rows(tmp_path, pair, field, changed, error):
    pair[1]["results"][0][field] = changed
    result = run_cli(tmp_path, pair)
    assert result.returncode == 2
    assert error in result.stderr


def test_incompatible_cpu(tmp_path, pair):
    pair[1]["environment"]["cpu_model"] = "another CPU"
    result = run_cli(tmp_path, pair)
    assert result.returncode == 2
    assert "different environment.cpu_model" in result.stderr


def test_failed_checks_and_coverage_remain_visible(tmp_path, pair):
    pair[1]["checks"][0]["passed"] = False
    pair[1]["results"][0]["valid_pixels"] -= 100
    result = run_cli(tmp_path, pair)
    assert result.returncode == 1
    assert "after failed benchmark check" in result.stderr
    assert "valid_pixels changed" in result.stderr


def test_tail_gate_compares_the_selected_percentile(tmp_path, pair):
    for report, p95 in zip(pair, (6.0, 8.0)):
        report["gate_stat"] = "p95"
        report["results"][0]["p95_ms"] = p95
    result = run_cli(tmp_path, pair, "--max-regression-pct", "10")
    assert result.returncode == 1
    assert "p95 regression" in result.stderr
    pair[1]["gate_stat"] = "p50"
    assert run_cli(tmp_path, pair).returncode == 2


def test_benchmark_requires_a_native_build_and_enough_tail_samples(monkeypatch, capsys):
    import runpy

    import depth_normals

    monkeypatch.setattr(depth_normals, "build_info", lambda: {"native_available": False})
    main = runpy.run_path(str(SCRIPT.with_name("benchmark.py")))["main"]
    for args, expected in (
        ([], "install the native extension"),
        (["--gate-stat", "p95", "--repeats", "7"], "at least 100"),
    ):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", *args])
        with pytest.raises(SystemExit):
            main()
        assert expected in capsys.readouterr().err


def test_implementation_selection_can_change_but_compiler_must_match(tmp_path, pair):
    pair[1]["environment"]["native"]["wls_fma"] = "hardware"
    result = run_cli(tmp_path, pair)
    assert result.returncode == 0 and "wls_fma" in result.stderr
    pair[1]["environment"]["native"]["compiler"] = "another compiler"
    assert run_cli(tmp_path, pair).returncode == 2


def test_legacy_ddm_defaults_match_explicit_settings(tmp_path, pair):
    pair[0]["results"][0]["method_settings"] = {"mode": "3f2n+ddm"}
    pair[1]["results"][0]["method_settings"] = {"mode": "3f2n+ddm", "ddm_lambda": 1.0}
    assert run_cli(tmp_path, pair).returncode == 0
    pair[1]["results"][0]["method_settings"]["ddm_lambda"] = 2.0
    assert run_cli(tmp_path, pair).returncode == 2
