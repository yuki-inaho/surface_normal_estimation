"""Execute the comparison notebook and publish its Markdown and HTML reports."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter

from depth_normals.reporting import SCENE_TITLES, format_metric_table

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/01_depth_surface_normals.ipynb"


def write_markdown_report(directory: Path) -> None:
    evaluation = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    sections = [
        "# 人工深度画像による表面法線の比較",
        "各シーンの入力、解析的な正解法線、方式ごとの推定法線と角度誤差を並べました。"
        "誤差の単位は度です。p50は中央値、p95は95パーセンタイルです。"
        "「有効 / 観測」は真値と入力深度がそろう画素のうち推定に成功した数を示します。"
        "「共通支持」では全方式が法線を返した同じ画素だけを比較します。",
        "[実行済みNotebook](../notebooks/01_depth_surface_normals.ipynb) · "
        "[評価JSON](evaluation.json) · [再現手順](../docs/evaluation.md)",
    ]
    for scene in sorted(evaluation["scenes"], key=lambda s: s["name"] != "noisy_missing_step"):
        name = scene["name"]
        title = SCENE_TITLES.get(name, name)
        height, width = scene["shape_hw"]
        metrics = {key: record["metrics"] for key, record in scene["predictions"].items()}
        sections.extend(
            [
                f"## {title}",
                f"{width} × {height}画素。真値 {scene['truth_pixels']:,}点、"
                f"観測 {scene['observed_pixels']:,}点、全方式の共通支持 "
                f"{scene['shared_valid_pixels']:,}点。",
                f"![{title}の観測深度、正解法線、観測画素、共通支持](figures/{name}_inputs.png)",
                f"![{title}の方式別の推定法線と角度誤差](figures/{name}_normals_and_errors.png)",
                format_metric_table(metrics),
            ]
        )
    if (directory / "benchmark.json").is_file():
        sections.extend(
            [
                "## VGA・QVGAの処理時間",
                "点は各シーンの中央値、線の右端はp95です。"
                "入力検証・出力配列の確保・法線計算を含みます。",
                "![VGAとQVGAの方式別処理時間](figures/runtime_vga_qvga.png)",
                "[各試行の時間と計測環境](benchmark.json) · [過去の比較計測](benchmarks/)",
            ]
        )
    (directory / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    with TemporaryDirectory(prefix="depth-normals-kernel-") as directory:
        kernel = Path(directory) / "depth-normals"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "depth-normals",
                    "language": "python",
                }
            )
        )
        connection = (
            {"transport": "ipc", "ip": str(Path(directory) / "kernel-ipc")}
            if os.name == "posix"
            else {"transport": "tcp", "ip": "127.0.0.1"}
        )
        manager = KernelManager(
            kernel_name="depth-normals",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]),
            **connection,
        )
        client = NotebookClient(
            notebook, km=manager, timeout=240, resources={"metadata": {"path": str(ROOT)}}
        )
        executed = client.execute(cleanup_kc=True)
    nbformat.validate(executed)
    (ROOT / "reports").mkdir(exist_ok=True)
    exporter = HTMLExporter(
        template_name="lab",
        mathjax_url="",
        require_js_url="",
        exclude_input=True,
        exclude_output_prompt=True,
    )
    report, _ = exporter.from_notebook_node(
        executed, resources={"metadata": {"name": "深度画像の表面法線推定"}}
    )
    report = report.replace('<html lang="en">', '<html lang="ja">', 1)
    # nbconvert still emits empty script URLs when configurable CDN paths are disabled.
    report = re.sub(r'<script src="">\s*</script>\s*', "", report)
    (ROOT / "reports/index.html").write_text(report, encoding="utf-8")
    nbformat.write(executed, NOTEBOOK)
    write_markdown_report(ROOT / "reports")
    print(f"Executed {NOTEBOOK.name}; exported reports/README.md and reports/index.html")


if __name__ == "__main__":
    main()
