# 方式を選んで深度画像から法線を求める

同じ方式で複数フレームを処理する場合は、カメラと方式を渡して `Estimator` を1度だけ作ります。1枚だけ計算する場合は `estimate(depth, camera, method)` を使えます。

```python
from depth_normals import Estimator, available_modes
from depth_normals.synthetic import plane_scene

scene = plane_scene((120, 160))
print(available_modes())
engine = Estimator(scene.camera, "radius-pca", threads=4)
result = engine.estimate(scene.depth)
print(result.normals.shape, result.valid.sum())
```

| モード名 | 組み込み設定 |
|---|---|
| `wls-uniform` | 重みが一様な9×9の逆深度回帰 |
| `wls-gaussian` | Gaussian重みの5×5回帰。方式省略時の既定 |
| `wls-path` | 5×5の回帰に逆深度の経路重みを適用 |
| `3f2n` | 3F2Nの基本法線 |
| `3f2n+` | 曲率による候補選択 |
| `3f2n+corr` | 相関による候補選択 |
| `3f2n+ddm` | DDMによる反復選択 |
| `d2nt` / `d2nt-dag` | 深度微分 / 不連続性を考慮した深度微分 |
| `cross-product` | 3D接線の外積 |
| `radius-pca` | 半径25 mmの球内の実測点にPCAを適用 |

設定ファイルの文字列を `Estimator(camera, mode)` に渡せます。未登録の名前には `ValueError` と有効な名前一覧が返ります。Notebookの最初のコードセルでも `selected_modes = ("3f2n", "radius-pca")` のように精度比較の対象を選べます。最後の速度図には保存済みのベンチマーク全体を表示します。方式の式、境界・欠測時の挙動、出典は [アルゴリズムと文献](methods.md) にあります。

## パラメータ・入力と出力

半径や重みを変えるには、文字列の代わりに設定オブジェクトを渡します。`get_method("wls-gaussian")` のように組み込み設定を取得することもできます。

```python
import numpy as np

from depth_normals import Camera, Estimator, RadiusPCA
from depth_normals.synthetic import plane_scene

camera = Camera.from_matrix([[580, 0, 319.5], [0, 585, 239.5], [0, 0, 1]])
scene = plane_scene((480, 640), camera=camera)
depth_mm = np.rint(scene.depth * 1000).astype(np.uint16)
method = RadiusPCA(radius_m=0.05, depth_sigma_m=0.025)
result = Estimator(camera, method, threads=4).estimate(depth_mm, unit="mm")
```

深度は画像の各画素における光軸Zです。カメラ内部行列はその深度画像の較正値を使います。単位は既定でmです。非正値、非有限値、boolマスクの外側、およびmm入力の65535は欠測です。3F2Nの内部演算にはfloat32を使い、正の有限深度が変換で0または無限大になる場合は `ValueError` が出ます。

出力は `normals[v,u]` がカメラ向きの単位法線、`valid` が有効画素、`status` が判定理由です。無効な法線はNaNです。WLSでは `result.patch` に勾配・残差などの診断量があり、近傍半径は画素単位です。球半径PCAでは半径をmで指定し、`support_count` と `planarity` を参照できます。

### WLSで法線だけを取得する

動画の各フレームで法線と判定理由を使う場合は、`WeightedPatch(diagnostics=False)` を指定します。回帰は倍精度で計算します。既定の出力は形状 `(H, W, 3)` の連続した `float32` 配列で、VGAの法線は約3.5 MiBです。`result.status` は同じ画像サイズの `uint8`、`result.patch` は `None` です。勾配・条件数・残差が必要な場合は既定の `diagnostics=True` を使います。

```python
import numpy as np
from depth_normals import Estimator, EstimatorConfig, WeightedPatch

method = WeightedPatch(EstimatorConfig(radius=4, spatial_sigma=None), diagnostics=False)
estimator = Estimator(camera, method, threads=4)
normals = np.empty((*depth_mm.shape, 3), dtype=np.float32)
result = estimator.estimate(depth_mm, unit="mm", out=normals)
assert result.normals is normals
```

`out=` には書き込み可能でアラインメントを満たすC連続の `float32` または `float64` 配列を渡せます。次のフレームで同じ配列を使うと、その配列を参照している以前の結果の法線も更新されます。保存するフレームはコピーし、同時に実行するフレームには個別の出力配列を渡してください。`out=` を省略した結果と各呼び出しの `status` は個別に保持できます。ネイティブの推定器は画像の前処理バッファをフレーム間で再利用します。

### DDMの候補選択を調整する

`ThreeFilters("3f2n+ddm", ddm_sigma=1.0, ddm_lambda=1.0, ddm_iterations=1)` が既定です。σは曲率で選んだ初期法線への距離、λは近傍の法線との距離に掛かります。`ddm_iterations` は候補を更新する回数です。λを0にすると曲率で選んだ初期法線が残ります。

公開APIは深度をmに統一します。QVGAの人工シーンをmmに量子化し、同じ深度をmとmmで入力するとDDMの法線は全画素で一致しました。既定のDDMと曲率選択を比べると、法線の成分差のL2ノルムが `1e-7` を超えたのは、雑音付き平面で共通有効75,072画素中0画素、雑音・欠測付き段差で48,972画素中75画素でした。既定値は移植元の設定で、各センサに対する最適値は実測に基づいて選びます。

## 自分の推定処理を注入する

`Estimator` は `EstimationMethod` の `bind(camera, *, threads)` を構築時に1回呼びます。返した関数にはフレームごとに、m単位のC連続float64深度画像と任意の画素信頼度・ペア重みが渡ります。mmの欠測符号とマスク外はNaNに変換済みです。独自実装では非正値と非有限値も欠測として扱い、入力を読み取り専用として使用します。

たとえば既存の方式に計時を加える場合、方式の一覧や `Estimator` を編集せずに次のように渡せます。

```python
from dataclasses import dataclass
from time import perf_counter

from depth_normals import Camera, EstimationKernel, EstimationMethod, Estimator, ThreeFilters
from depth_normals.synthetic import plane_scene


@dataclass
class TimedMethod:
    inner: EstimationMethod

    def bind(self, camera: Camera, *, threads: int) -> EstimationKernel:
        predict = self.inner.bind(camera, threads=threads)

        def timed(depth_m, *, confidence, pair_weights):
            start = perf_counter()
            result = predict(depth_m, confidence=confidence, pair_weights=pair_weights)
            print(f"{(perf_counter() - start) * 1000:.2f} ms")
            return result

        return timed


scene = plane_scene((48, 64))
engine = Estimator(scene.camera, TimedMethod(ThreeFilters("3f2n+")), threads=2)
result = engine.estimate(scene.depth)
```

アプリ固有の名前は呼び出し側の辞書で管理できます。たとえば `methods = {"timed-curvature": TimedMethod(ThreeFilters("3f2n+"))}` を用意し、設定ファイルから読んだ名前を `Estimator(camera, methods[name])` に渡します。

独自アルゴリズムは同じ契約で `Estimate(normals, status)` を返します。法線は `(H, W, 3)` の浮動小数点配列（float32またはfloat64）、状態は `(H, W)` のuint8です。通常の呼び出しでは、それぞれの結果を後続フレームの計算後も保持できるようにします。独自方式が出力バッファの再利用に対応する場合は、バインド先の関数でキーワード引数 `out` を受け取ります。
