# 深度画像の表面法線推定

`depth_normals` は深度画像とカメラの内部パラメータから、各画素のカメラ向きの単位法線を推定するPythonパッケージです。

次の例では人工平面で3F2N+ DDMを試せます。[インストール手順](docs/installation.md)

```python
from depth_normals import Estimator
from depth_normals.synthetic import plane_scene

scene = plane_scene((48, 64))
estimator = Estimator(scene.camera, "3f2n+ddm")
result = estimator.estimate(scene.depth)
print(result.normals.shape)  # (48, 64, 3)
```

- [モードの選び方と推定処理の差し替え](docs/usage.md)
- [各アルゴリズムの説明・理論・文献](docs/methods.md)
- [人工5シーンの推定結果・精度表・速度図](reports/README.md) · [評価の再現手順](docs/evaluation.md) · [実行済みNotebook](notebooks/01_depth_surface_normals.ipynb)

[![雑音・欠測付き段差の入力深度、正解法線と評価対象画素](reports/figures/noisy_missing_step_inputs.png)](reports/README.md)
