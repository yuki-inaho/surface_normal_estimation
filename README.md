# 深度画像の表面法線推定

カメラ内部較正と深度画像から法線を計算する、型付きPython APIとnanobind / C++17のパッケージです。重み付き逆深度回帰、3F2Nと3F2N+、D2NTとDAG、3D接線の外積、メートル単位の球半径PCAを同じ入口から実行できます。

[比較HTML](reports/index.html) · [実行済みNotebook](notebooks/01_depth_surface_normals.ipynb) · [方式と文献](docs/methods.md) · [重み付きパッチの理論PDF](docs/theory/weighted_patch_surface_normals_ja.pdf)

![人工段差の深度・解析法線・観測・共通支持](reports/figures/step_inputs.png)

## 使い方

Python 3.10以上とC++17コンパイラが必要です。この環境ではLinux・Python 3.11・GCCで検証しました。ソースから始める場合はリポジトリ直下で実行します。

```bash
uv sync --locked --python 3.11 --all-extras
uv run --locked --all-extras pytest -q
```

```python
import numpy as np

from depth_normals import Camera, Estimator, RadiusPCA
from depth_normals.synthetic import plane_scene

camera = Camera(fx=580.0, fy=585.0, cx=319.5, cy=239.5)
scene = plane_scene((480, 640), camera=camera)
depth_mm = np.rint(1000 * scene.depth).astype(np.uint16)

engine = Estimator(camera, RadiusPCA(radius_m=0.025), threads=4)
result = engine.estimate(depth_mm, unit="mm")
print(result.normals.shape, int(result.valid.sum()))
# result.planarity、result.support_count も H×W
```

- 実写では `camera` に当該深度画像の内部較正を指定します。`Camera.from_matrix(K)` も使えます。距離は光軸Z、配列は `[v,u]`。既定はmです。mm入力では0と65535を欠測として扱います。
- `result.normals` はカメラ向きの単位ベクトルです。無効画素の成分はNaN、理由は `result.status`。WLSでは勾配、残差などを `result.patch` から読めます。
- 方式を切り替える場合は `WeightedPatch(EstimatorConfig(radius=4, spatial_sigma=None))`、`ThreeFilters(mode="3f2n+")`、`DepthDerivative(dag_tau_m=0.01)` などを渡します。画像パッチの半径は画素、`RadiusPCA` の半径はmです。0.05 m球と深度差のGaussianを使う例は `RadiusPCA(0.05, depth_sigma_m=0.025)` です。

## 人工データと速度を再現する

```bash
uv run --locked --all-extras python scripts/benchmark.py --threads 4 --repeats 7
uv run --locked --all-extras python scripts/render_notebook.py
```

Notebookには傾斜平面、段差、球面、雑音付き平面、雑音と欠測を含む段差の5ケースを収録しました。各ケースで観測、真値、法線、角度誤差、境界と内部の有効点を確認できます。同一シーンの正解との比較結果は [評価JSON](reports/evaluation.json)、PNGと実行済みHTMLは [reports](reports/) にあります。

| 方式 | VGA p50（ms/枚） | QVGA p50（ms/枚） |
|---|---:|---:|
| 一様WLS、9×9 | 19.9–23.0 | 3.3–4.5 |
| 3F2N | 11.8–12.6 | 2.6–3.0 |
| 球半径PCA、25 mm | 59.7–62.8 | 7.0–7.2 |

Intel Core i7-9750H、4スレッド指定、傾斜平面と欠測付き段差それぞれ7反復の範囲。入力検証と出力確保を含む推定APIで計時しました。50 mm、DAG、DP、DDM、直接回帰やスカラーとの比較は [速度図](reports/figures/runtime_vga_qvga.png) と [計測JSON](reports/benchmark.json) にあります。球半径PCAの実行時命令セットは `build_info()` で確認できます。

## パッケージと開発

```bash
uv build
uv pip install dist/*.whl
uv run --locked --all-extras ruff check .
```

wheelはビルド先のPython ABI・OS・アーキテクチャに依存します。sdistはC++・ビルド定義・実行済みNotebookを含み、上記の再現コマンドでHTML・PNG・JSONを生成できます。推定の実行時依存はNumPy、Notebook用の依存は `report` extraです。ネイティブコードと参照実装の役割は [実装仕様と来歴](docs/methods.md)、途中レビューと計測の判断は [作業記録](temp/workdoc_Dec02-2026_depth_normals.md) に記録しました。
