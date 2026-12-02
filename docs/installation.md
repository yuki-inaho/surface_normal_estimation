# インストール

Python 3.10以上に対応します。ソースからビルドする場合はC++17コンパイラとuvを用意し、リポジトリ直下で実行してください。開発環境はLinux、Python 3.11、GCCで検証しています。

## ソースから試す

```bash
uv sync --locked --python 3.11 --all-extras
uv run --locked --all-extras python -c "from depth_normals import build_info; print(build_info()['native_available'])"
```

`True` が表示されたら、ネイティブ拡張を読み込めています。推定時の依存はNumPyです。`--all-extras` にはテスト用の `dev` とNotebook用の `report` が含まれます。[最初の推定例](../README.md) · [モードの選び方](usage.md)

## テストとビルド

```bash
uv run --locked --all-extras pytest -q
uv run --locked --all-extras ruff check .
uv build --python 3.11
```

`dist/` にwheelとソース配布物（sdist）ができます。wheelはビルド先のPython ABI・OS・アーキテクチャに依存します。対応する環境で `uv pip install dist/depth_surface_normals-0.3.0-cp311-cp311-linux_x86_64.whl` を実行すると導入できます。

sdistにはC++ソース、ビルド定義、ドキュメント、実行済みNotebookが含まれます。HTML・PNG・評価JSONの生成手順は[人工データでの評価](evaluation.md)にあります。
