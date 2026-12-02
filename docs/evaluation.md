# 人工データでの精度評価と速度計測

5種類の人工シーンで観測深度、正解法線、推定法線、角度誤差を比較します。平面と球面では形状の違いを、段差では境界付近の誤差を、雑音付き平面と雑音・欠測付き段差では観測の劣化による変化を確認できます。[比較結果を開く](../reports/index.html) · [実行済みNotebook](../notebooks/01_depth_surface_normals.ipynb) · [評価JSON](../reports/evaluation.json)

![人工段差の観測深度、正解法線、観測画素、全方式に共通する有効画素](../reports/figures/step_inputs.png)

## 評価を再現する

開発環境を準備し、リポジトリ直下で実行します。速度計測にはOpenMP対応のビルドを使います。[インストール手順](installation.md)

```bash
uv run --locked --all-extras python scripts/benchmark.py --threads 4 --repeats 7
uv run --locked --all-extras python scripts/render_notebook.py
```

1つ目のコマンドはVGA・QVGAで入力検証と出力確保を含む `Estimator.estimate` の実行時間を測り、`reports/benchmark.json` に保存します。2つ目はNotebookを実行し、精度と速度の図、`reports/evaluation.json` と `reports/index.html` を再生成します。

## リファクタリング前後を比較する

E2Eテストでは、Notebookと同じQVGAの5シーンを生成し、11設定の推定結果を解析的な正解法線と照合します。角度誤差の95パーセンタイル、有効画素率、欠測画素への誤出力、段差境界の有効画素率を検査します。境界を保存する5設定では境界上の角度誤差も検査します。[テストの入力と合格条件](../tests/test_synthetic_e2e.py)

同じマシンで、ほかの処理によるCPU負荷が低いときに計測します。変更前の結果を保存します。

```bash
uv sync --locked --all-extras --reinstall-package depth-surface-normals
uv run --locked --all-extras pytest -q tests/test_synthetic_e2e.py
uv run --locked --all-extras python scripts/benchmark.py --out temp/before.json
```

変更後はC++の変更も含めて再ビルドし、テストと計測を繰り返します。

```bash
uv sync --locked --all-extras --reinstall-package depth-surface-normals
uv run --locked --all-extras pytest -q
uv run --locked --all-extras python scripts/benchmark.py --out temp/after.json
uv run --locked --all-extras python scripts/compare_benchmarks.py temp/before.json temp/after.json
```

比較コマンドは入力深度のハッシュ、カメラ、方式の設定、計測環境を照合してから、シーン・解像度・方式・スレッド数ごとの中央値（p50）と増減率を表示します。速度基準や同値検査の失敗、有効画素数の変化がある場合は終了コード1を返します。`--max-regression-pct 10` を付けると、いずれかの条件でp50が10%を超えて悪化した場合も検出できます。

### 末尾遅延を判定する

既定の絶対時間基準は中央値（p50）に適用します。7反復で書き出すp95は参考値です。同じ処理時間の上限をp95で検査する場合は、1条件100反復以上を指定します。たとえば、次のコマンドは一様WLSに絞り、VGA・QVGA各2シーンのp95を判定します。

```bash
uv run --locked --all-extras python scripts/benchmark.py --modes wls-uniform --gate-stat p95 --repeats 100 --out temp/wls-p95.json
```

同じ方式・反復数・判定指標で採った2回分を比較できます。絶対時間の判定を持つプリセットは一様WLS、3F2N基本、25 mm球PCAです。ほかの方式も `--modes` に指定して各回の所要時間を保存できます。

## 保存済みの速度結果

初版（`88742fc`）の計測です。Intel Core i7-9750H、4スレッドで、傾斜平面と雑音・欠測付き段差をそれぞれ7回測りました。表の範囲は2シーンそれぞれのp50です。50 mmの球半径、DAG、DP、DDM、直接回帰とスカラー実装も同じ計測記録に含まれます。[速度図](../reports/figures/runtime_vga_qvga.png) · [全計測値と環境](../reports/benchmark.json)

| 方式 | VGA p50（ms/枚） | QVGA p50（ms/枚） |
|---|---:|---:|
| 一様WLS、9×9 | 19.9–23.0 | 3.3–4.5 |
| 3F2N | 11.8–12.6 | 2.6–3.0 |
| 球半径PCA、25 mm | 59.7–62.8 | 7.0–7.2 |

DDMの候補選択時の法線符号を修正する前の行並列化については、変更前後の実装の計測順を入れ替え、各実装・条件を4スレッドで28回ずつ測りました。VGAの平面ではp50が138.7→100.0 ms、雑音・欠測付き段差では124.5→92.2 msでした。QVGAではそれぞれ37.1→23.9 ms、28.8→20.1 msでした。QVGAの5シーンとVGAの2シーンで、入力深度、出力法線、有効マスク、状態コードのバイト列が両版で一致しています。[各反復の計測値とハッシュ](../reports/ddm-sweep-comparison.json) · [実装・評価の作業記録](../temp/workdoc_Dec02-2026_depth_normals.md)
