"""Execute the authoring notebook in the current uv environment and export static HTML."""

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

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/01_depth_surface_normals.ipynb"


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
    print(f"Executed {NOTEBOOK.name}; exported reports/index.html")


if __name__ == "__main__":
    main()
