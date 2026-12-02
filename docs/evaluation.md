# 人工データでの精度評価と速度計測

5種類の人工シーンで観測深度、正解法線、推定法線、角度誤差を比較します。平面と球面では形状の違いを、段差では境界付近の誤差を、雑音付き平面と雑音・欠測付き段差では観測の劣化による変化を確認できます。[シーン別の結果と精度表](../reports/README.md) · [実行済みNotebook](../notebooks/01_depth_surface_normals.ipynb) · [評価JSON](../reports/evaluation.json)

![人工段差の観測深度、正解法線、観測画素、全方式に共通する有効画素](../reports/figures/step_inputs.png)

## WLS 0.3.0の法線専用出力

半径4画素の9×9一様窓について、同じ人工平面と雑音・欠測付き段差で、0.2.1と0.3.0の公開API `Estimator.estimate` を計測しました。法線専用は `WeightedPatch(diagnostics=False)`、出力再利用は `out=` にC連続のfloat32配列を渡します。各条件で推定器を使い回し、カメラとメートル単位の連続float64入力を固定しました。出力の確保や検証、フレームの前処理とOpenMPによる回帰は計測に含みます。シーン生成、真値照合、出力の破棄は計測の外です。

Linuxランナー（AMD EPYC 7763、仮想マシンの2コア・4論理CPU）で各条件を50回ずつ、方式の順序を前後で逆転して計100回測りました。一様WLSの10 ms目標はVGAで2場面とも達成しました。各欄は **p50 / p95、単位はms** です。[計測JSON](../reports/benchmarks/wls-compact-hosted.json) · [実行したGitHub Actionsジョブ](https://github.com/yuki-inaho/surface_normal_estimation/actions/runs/46874902038)

| 入力 | 0.2.1 全診断 | 0.3.0 全診断 | 0.3.0 法線のみ | 0.3.0 法線のみ・出力再利用 |
|---|---:|---:|---:|---:|
| VGA 平面 | 8.44 / 8.68 | 6.70 / 6.81 | 1.48 / 1.53 | 1.49 / 1.53 |
| VGA 欠測付き段差 | 12.44 / 13.09 | 9.17 / 9.26 | 3.05 / 3.12 | 3.08 / 3.15 |
| QVGA 平面 | 2.36 / 2.49 | 1.81 / 1.86 | 0.47 / 0.51 | 0.48 / 0.50 |
| QVGA 欠測付き段差 | 3.38 / 4.14 | 2.41 / 2.44 | 0.85 / 0.90 | 0.87 / 0.90 |

### 共有Linux機での所要時間

Intel Core i7-9750Hの6物理コアにCPU割り当てを固定し、各条件100回、合計3,200試行を測りました。1分ロードアベレージは26.2〜28.4でした。待機スレッドのスピンによるCPU消費が予備計測で大きかったため、両ビルドとも正式計測では `OMP_WAIT_POLICY=PASSIVE` を指定しました。VGAの両場面で旧版から短縮しましたが、この共有機では4スレッド・6スレッドともVGAのp50は10 msを超えました。[各回の実時間・プロセスCPU時間・数値の照合結果](../reports/benchmarks/wls-compact-linux.json)

| 入力 | スレッド数 | 0.2.1 全診断 p50 (ms) | 0.3.0 全診断 p50 (ms) | 0.3.0 法線のみ・出力再利用 p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| VGA 平面 | 4 | 34.71 | 27.39 | 12.10 / 19.17 |
| VGA 欠測付き段差 | 4 | 57.07 | 36.14 | 17.01 / 29.22 |
| VGA 平面 | 6 | 34.76 | 25.15 | 11.44 / 27.48 |
| VGA 欠測付き段差 | 6 | 45.63 | 30.06 | 18.44 / 35.43 |
| QVGA 平面 | 4 | 16.01 | 11.40 | 5.89 / 14.55 |
| QVGA 欠測付き段差 | 4 | 20.60 | 12.77 | 7.29 / 20.16 |
| QVGA 平面 | 6 | 16.59 | 10.56 | 4.98 / 12.24 |
| QVGA 欠測付き段差 | 6 | 18.54 | 13.28 | 6.34 / 13.53 |

### 数値の照合

公開版0.2.1を基準に7種類の合成入力で94条件を照合しました。半径1〜12、一様重みとガウス重み、直接集計と最適化、マスク・信頼度・経路重みを含みます。延べ26,112,000画素で、3経路とも状態コードとチャネルごとのNaN、正負の無限大の位置が一致しました。法線成分の最大絶対差は全診断で $1.71\times10^{-13}$、法線専用でfloat64が $1.03\times10^{-13}$、float32が $2.98\times10^{-8}$ です。残差RMSの最大絶対差は $5.60\times10^{-13}\,\mathrm{m}^{-1}$ でした。シーン別スケール、閾値、入力・拡張のSHA-256は比較結果にあります。[全チャネルの比較結果](../reports/benchmarks/wls-output-parity.json)

### 同じ条件で測り直す

Linuxで両版のwheelを別々に展開します。下記の基準値キャッシュには約2 GiBの空き容量が必要です。`taskset` には対象マシンで使用できる4つのCPUを指定してください。

```bash
uv sync --locked --no-install-project --python 3.11
mkdir -p temp/wls-check/{old-src,old-dist,new-dist,before,after}
git archive eeb3dd282a561c401ea91badd723199c7d2f29b3 | tar -x -C temp/wls-check/old-src
uv build temp/wls-check/old-src --wheel --python 3.11 --out-dir "$PWD/temp/wls-check/old-dist"
uv build --wheel --python 3.11 --out-dir temp/wls-check/new-dist
unzip -oq temp/wls-check/old-dist/*.whl -d temp/wls-check/before
unzip -oq temp/wls-check/new-dist/*.whl -d temp/wls-check/after
.venv/bin/python scripts/compare_wls_accuracy.py reference --install temp/wls-check/before --reference temp/wls-check/arrays
.venv/bin/python scripts/compare_wls_accuracy.py compare --install temp/wls-check/after --reference temp/wls-check/arrays --out temp/wls-check/parity.json
taskset -c 0-3 .venv/bin/python scripts/benchmark_wls_pair.py \
  --before temp/wls-check/before --after temp/wls-check/after --threads 4 \
  --weights uniform --normals-only --wait-policy PASSIVE --warmups 5 --repeats 50 \
  --out temp/wls-check/latency.json
```

## 評価を再現する

開発環境を準備し、リポジトリ直下で実行します。速度計測にはOpenMP対応のビルドを使います。[インストール手順](installation.md)

```bash
uv run --locked --all-extras python scripts/benchmark.py --threads 4 --repeats 7
uv run --locked --all-extras python scripts/render_notebook.py
```

1つ目のコマンドはVGA・QVGAで入力検証と出力確保を含む `Estimator.estimate` の実行時間を測り、`reports/benchmark.json` に保存します。2つ目はNotebookを実行し、精度と速度の図、`reports/evaluation.json`、GitHub上で読める `reports/README.md`、単体で保存できる `reports/index.html` を再生成します。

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

同じ方式・反復数・判定指標で採った2回分を比較できます。絶対時間の判定を持つプリセットは一様WLS、3F2N基本、25 mm球PCAです。ほかの方式も `--modes` に指定して各回の所要時間を保存できます。比較時にFMAやPCAの実行経路が変わった場合は、その差を標準エラーに表示します。

最適化後のWLSを含む中間ビルドで、共有のi7-9750HのCPU 0–3に固定し、一様WLSを各100回計った結果、平面 / 欠測付き段差のp95はVGA 91.2 / 118.0 ms、QVGA 44.7 / 34.4 msでした。4条件とも従来のp50用目安（VGA 33.3、QVGA 16.7 ms）をp95に適用した基準を超えました。直接計算および1スレッドとの同値検査は8件すべて通過しました。[100試行の測定値とCPU割り当て](../reports/benchmarks/wls-tail-latency.json)

## 保存済みの速度結果

0.2.1の公開版を同じi7-9750H（12論理CPU）、4スレッドで計測しました。平面と雑音・欠測付き段差、VGAとQVGAを組み合わせた実装間の同値検査は24件すべて通過しました。1分ロードアベレージは開始時37.9、終了時38.4で、絶対時間の目安を満たしたのは12条件中1件（QVGA・欠測付き段差の25 mm球PCA、p50 25.6 ms）でした。以下の過去版とは計測時のホスト負荷が異なります。[0.2.1の全72条件と各回の測定値](../reports/benchmark.json)

0.2.0の最終ビルドをi7-9750H（12論理CPU）の共有Linux機で計測しました。1分ロードアベレージは開始時25.1、終了時25.5でした。4スレッドの絶対時間の目安を満たしたのは12条件中2条件で、いずれもQVGAの25 mm球半径PCA（平面23.9 ms、欠測付き段差21.0 ms）です。直接計算やスレッド数との同値検査は24件すべて通過しました。下の表は別の時点の測定です。実装変更の効果は、後続節にある同条件で旧新版を交互に実行した結果に示します。[0.2.0の全72条件と各回の測定値](../reports/benchmarks/benchmark-0.2.0.json)

初版（`822d2b5`）の計測です。Intel Core i7-9750H、4スレッドで、傾斜平面と雑音・欠測付き段差をそれぞれ7回測りました。表の範囲は2シーンそれぞれのp50です。50 mmの球半径、DAG、DP、DDM、直接回帰とスカラー実装も同じ計測記録に含まれます。[初版の全計測値と環境](../reports/benchmarks/benchmark-0.1.0.json)

| 方式 | VGA p50（ms/枚） | QVGA p50（ms/枚） |
|---|---:|---:|
| 一様WLS、9×9 | 19.9–23.0 | 3.3–4.5 |
| 3F2N | 11.8–12.6 | 2.6–3.0 |
| 球半径PCA、25 mm | 59.7–62.8 | 7.0–7.2 |

DDMの候補選択時の法線符号を修正する前の行並列化については、変更前後の実装の計測順を入れ替え、各実装・条件を4スレッドで28回ずつ測りました。VGAの平面ではp50が138.7→100.0 ms、雑音・欠測付き段差では124.5→92.2 msでした。QVGAではそれぞれ37.1→23.9 ms、28.8→20.1 msでした。QVGAの5シーンとVGAの2シーンで、入力深度、出力法線、有効マスク、状態コードのバイト列が両版で一致しています。[各反復の計測値とハッシュ](../reports/benchmarks/ddm-sweep-comparison.json)

### 3F2Nの直接出力と3F2N+の行並列化

DDMの符号修正版 `30c8003` を基準に、基本3F2Nの出力配列への直接書き込み、曲率・不連続度の計算と候補選択の行並列化を検証しました。VGAとQVGAの平面・欠測付き段差を4モードで処理し、16条件すべてで法線と状態コードのSHA-256が両版で一致しました。

初回は全解像度でスコア計算を並列化した候補を使い、共有マシンで4スレッドを指定して旧版・新版・新版・旧版の順に計測しました。各ブロックで2回ウォームアップして5回計時し、各版10回の中央値を比較しました。基本3F2Nのp50は4条件で22〜35%短縮しました。改良モードではVGAの欠測付き段差で曲率が20%、相関が40%短縮し、QVGAの同じシーンではそれぞれ47%、45%増加しました。[各ブロックの実測値と出力ハッシュ](../reports/benchmarks/three-filters-optimization.json)

そこでQVGAの2方式について、4つの物理コアに固定して旧版、スコア並列版、追加のスコア計算・候補選択だけを直列に戻した版を比較しました。各版27回のp50です。4条件すべてで3版の出力ハッシュが一致しました。

| 入力・方式 | 旧版（ms） | スコア並列（ms） | スコア直列（ms） |
|---|---:|---:|---:|
| 平面・曲率 | 33.46 | 34.42 | 30.99 |
| 欠測付き段差・曲率 | 28.02 | 26.52 | 26.84 |
| 平面・相関 | 41.15 | 33.67 | 45.25 |
| 欠測付き段差・相関 | 42.77 | 35.98 | 42.20 |

曲率専用モードでは76800画素以下で曲率と候補選択を直列実行します。相関は両シーンで並列版が速かったため、両解像度でスコア計算と候補選択を並列化しています。DDMの各処理は従来どおり指定スレッド数を使います。

同じ4モードを計るには、上の比較手順で両版のネイティブ拡張をビルドし、共通の計測スクリプトで次のコマンドを実行します。ブロックごとに `--out` のファイル名を変えます。各JSONの `results` に入力深度・法線・状態コードのSHA-256があり、同じ解像度・シーン・方式・スレッド数の行を照合できます。

採用した変更の前後は `513ec7c` と `febeac7` です。各コミットを別々の作業ディレクトリにチェックアウトし、それぞれの直下で実行できます。両版に下記の計測オプションと出力ハッシュ記録が含まれます。

```bash
OPENBLAS_NUM_THREADS=1 uv run --locked --all-extras python scripts/benchmark.py \
  --modes 3f2n 3f2n+ 3f2n+corr 3f2n+ddm --threads 4 --warmups 2 --repeats 5 \
  --out temp/three-filters-block1.json
```

### WLSの作業メモリとFMA

一様矩形とガウス重みの計算では、画像をタイルに分け、各ワーカーが現在の窓に必要な行だけをリングバッファに保持します。VGA、9×9、4ワーカーでは横方向モーメントの作業領域が18.75 MiBから288 KiBに減ります。各フレームに返す法線と全診断量は独立した配列です。x86の対応CPUではFMA命令を使い、他のCPUでは同じ式を `std::fma` で計算します。使用中の経路は `build_info()["wls_fma"]` で確認できます。

一様矩形9×9を4スレッドで実行した場合、VGAの平面でp50が108.8→44.4 ms、p95が204.9→84.5 ms、雑音・欠測付き段差でそれぞれ125.1→61.6 ms、236.0→97.1 msでした。平面の呼び出し1回当たりのマイナーページフォールト数の中央値は5,984→0でした。比較した4スレッドの8条件ではp50が15〜59%短縮しました。8スレッドではVGAの4条件で2〜55%短縮し、QVGAの平面では一様矩形で43%、ガウス重みで29%長くなりました。計測中の1分ロードアベレージは26〜32です。

各条件について旧・新・新・旧の順に実行し、各ブロックで2回ウォームアップして15回計時しました。各版30回のp50・p95を使い、QVGA・VGA、2シーン、2種類の重み、4・8スレッドを組み合わせた16条件で状態コードと全診断量を照合しました。状態コードは全画素で一致し、最大絶対差は法線の各成分で1.84×10⁻¹⁰、逆深度の残差RMSで3.87×10⁻¹³ m⁻¹でした。別途、同じソースをFMA無効の `-Ccmake.define.PATCHNORMALS_ENABLE_FMA=OFF` でもビルドし、半径とカーネルを変えた18条件でポータブル版とFMA版の出力がバイト単位で一致しました。[各サンプルと診断量の照合結果](../reports/benchmarks/wls-kernel-comparison.json)

Linux環境で次のコマンドをリポジトリ直下から実行すると、WLSの変更前後を個別のwheelにビルドし、両方を同じPython・NumPyで計測できます。

```bash
bench_dir=$(mktemp -d)
for variant in before after; do
  revision=435ca4f
  if [ "$variant" = after ]; then revision=1162d9e; fi
  mkdir "$bench_dir/$variant-src"
  git archive "$revision" CMakeLists.txt pyproject.toml README.md LICENSE cpp src |
    tar -x -C "$bench_dir/$variant-src"
  uv build "$bench_dir/$variant-src" --python 3.11 --wheel --out-dir "$bench_dir/$variant-dist"
  python3 -m zipfile -e "$bench_dir/$variant-dist/"*.whl "$bench_dir/$variant"
done
uv run --locked --all-extras python scripts/benchmark_wls_pair.py \
  --before "$bench_dir/before" --after "$bench_dir/after" --out temp/wls-comparison.json
```

## 球半径PCAの探索範囲と速度

画素の横・縦・二つの対角方向から球の投影範囲を絞り、行ごとに候補列を決めます。VGA・QVGAの平面と雑音・欠測付き段差を半径25 mm・50 mmで評価した8条件では、SIMDの4画素単位に揃えた後の走査画素数は17.9～25.0%減りました。旧版と新版の支持点数・状態コードは全画素で一致し、法線成分の最大差は1.2×10⁻¹⁵でした。

共有マシン上の同じ4物理コアに固定し、旧・新・新・旧の順で各3回計測しました。各版6回の実時間の中央値は、QVGAの4条件で10～42%、VGAの段差で18～32%短縮しました。VGAの平面では50 mmがほぼ横ばい、25 mmが204.7→330.6 ms（61.5%増）でした。25 mmでは旧版の2ブロックの中央値は224.5 msと179.8 ms、新版は269.6 msと379.2 msでした。

VGA平面・25 mmを1コア・1スレッドでも同じ順序で確認しました。各版6回の中央値は、プロセスCPU時間が391.2→347.5 ms、実時間が516.3→438.9 msでした。4スレッド時の遅延増加の原因はこの計測では特定していません。[条件別の候補数・各試行の時間・出力の一致](../reports/benchmarks/radius-projection-comparison.json)

同じVGA平面・25 mmを元の4コア・4スレッドで再計測しました。各ブロックで2回のウォームアップ後に7回測り、各版14回の中央値は、実時間が311.3→271.7 ms（12.7%短縮）、全スレッドを合計したプロセスCPU時間が431.4→382.2 ms（11.4%短縮）でした。新版の実時間のブロック中央値は229.1 msと345.9 msに分かれ、初回の61.5%増は再現しませんでした。[4スレッド追試の各回の値](../reports/benchmarks/radius-projection-comparison.json)
