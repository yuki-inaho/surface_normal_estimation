# 深度画像から表面法線を推定する方式

入力は歪み補正済みの深度 `Z[v,u]` とカメラ内部行列 `K`。距離は光軸方向。各点は `Z K⁻¹[u,v,1]ᵀ` で求まる。推定座標はカメラの右・下・前。カメラ視線との内積が正なら単位法線を反転する。視線と直交する法線の符号は不定。mmの `0` と `65535`、非正値・非有限値、マスク外は観測欠落。出力の欠測・退化法線はNaN。RGBを必要としない。

式、原著との選択規則の違い、回帰テストは[理論式と公開APIの対応](theory/implementation.md)にまとめた。

| 設定 / 方式 | 推定するもの | 出典と実装の範囲 |
|---|---|---|
| `WeightedPatch` | 自由切片と二方向の勾配をもつ逆深度の加重最小二乗。任意オフセット、固定空間重み、深度差、画素信頼度、ペア重み、単調経路DP | 提供理論 §4–6・§9・§11。任意重みは直接集計、一様矩形は行・列の移動和、固定分離重みは二段の1次元モーメントを使う。 |
| `ThreeFilters(mode="3f2n")` | 逆深度勾配と3D近傍から推定した成分の平均または中央値 | [Fan et al., 3F2N](https://arxiv.org/abs/2005.08165)。移植元の有限差分/Sobelとmean/median。 |
| `ThreeFilters(mode="3f2n+")` | 3F2N出力を深度曲率で選び直す | [Yang et al., 3F2N+](https://arxiv.org/abs/2312.07964v1) §III-A。著者公開の曲率選択を扱う移植元実装。 |
| `ThreeFilters(mode="3f2n+corr")`, `"3f2n+ddm"` | 近傍の相関評価と、DDMの局所反復で法線候補を選ぶ | 同 §III-B/C。Kendall係数は不連続度として最小化し、DDMは前回の法線を参照して同期更新する。候補集合と既定値は[移植元の記載](https://github.com/yuki-inaho/Three-Filters-to-Normal/blob/fed342cb0175b9c31bbaf4dfe34b6810b0b65661/README.md)に従う。 |
| `DepthDerivative()`, `DepthDerivative(dag_tau_m=...)` | 光軸Zの微分から直接変換。DAG指定時は絶対ラプラシアンに基づく前後差分の加重 | [Feng et al., D2NT](https://arxiv.org/html/2304.12031) §III-A/B。左右上下の欠測処理とソフト最小値の閾値は下記。 |
| `CrossProduct` | 深度から復元した対向点の2接線の外積 | [D2NT §II-BのCP2TVへの参照](https://arxiv.org/html/2304.12031#S2.SS2)。中心の左右上下の実測から接線を得る。 |
| `RadiusPCA` | 3Dの中心からメートル半径内の点の共分散。最小固有値の固有ベクトルと平面度を計算 | [Holzer et al., organized point cloud normal estimation](https://doi.org/10.1109/IROS.2012.6385999) を関連文献に、画像から厳密な球内支持を求める。 |

[SDA-SNE原著](https://arxiv.org/abs/2208.08667v1) は状態を持つ多方向DPと再帰的補間を用いる。提供理論の単調経路DPは、逆深度の隣接差で定めた非負の辺費用を近傍中心から最小化し、経路費用をWLSの観測重みへ反映する。カーネルが解く経路集合は提供理論の定義に対応する。

WLSの経路重みは、予備勾配を0として辺費用を `(Δρ / path_sigma)²`、最小経路費用を `D` として重みを `exp(-D / path_tau)` とする。逆深度 `ρ = 1/z` と `path_sigma` の単位は m⁻¹、`path_tau` は無次元。たとえば逆深度がちょうど1σ異なる境界を1回越え、それ以外の差が0なら、`path_tau=0.5` で重みは `exp(-2)` になる。コミット `822d2b5` は辺費用をこの式の半分としていた。当時の経路重みを再現するには、`path_sigma` を保ち、`path_tau` に当時の2倍を指定する。[理論式 eq:edge-cost と eq:dp](theory/weighted_patch_surface_normals_ja.tex)

## 共通の規則

- 公開入口は `depth_normals.estimate(depth, camera, method=..., unit="m", mask=..., threads=...)`。方式ごとの設定値は型を持つ。既定は `WeightedPatch()`。反復計算では設定をまとめた `Estimator` を再利用できる。
- `WeightedPatch` は切り詰めた観測近傍を使用。回帰の状態、勾配、中心逆深度、残差等は `Estimate.patch` から得る。3F2Nはゼロスキューを要求する。
- 外積とD2NTは有効な中心・対向両軸の有効支持を必要とする。DAGは前後差分の重みを近傍点の4近傍絶対ラプラシアンで決める。ラプラシアンの支持が片側だけあるときはその側を用い、両側の支持が欠ける場合はその画素を無効とする。閾値は光軸深度をmへ正規化した上で指定する。方向を決めるラプラシアンは著者実装のDLF-alphaに対応する。MRFによる後段の法線改良は本パッケージのD2NTモードには含めていない。
- 球PCAは球を囲む画像上の探索域を求め、候補を三次元距離で選別する。重みは既定で一様、`depth_sigma_m` 指定時は中心との光軸深度差に対するGaussian。固有値の差が乏しい線・等方分布は無効。平面度は昇順固有値で `(λ₁−λ₀)/λ₂`。

## 実行経路と最適化

- Pythonの `api.py` が単位、マスク、型を揃える。構築時に方式の `bind` がカメラとスレッド数を受け取り、各フレームはそこで得た関数で推定する。[方式選択と依存性注入](usage.md)。nanobindのバインディングは画像の型・形状・配列の重複を検査し、計算中はGILを解放する。処理中の入力配列は呼出元で書き換えない。
- WLSは `cpp/core.cpp` の共通回帰・退化判定を使う。`cpp/rectangle.inc` の一様矩形は、欠測を除いたまま行・列で窓を1画素ずつ動かして十分統計量を更新する。画像を2次元タイルに分け、各ワーカーは近傍に必要な行だけをリングバッファに保持する。作業配列は呼び出し単位で確保し、返した法線と診断量は次のフレームの計算後も保持できる。信頼度を省略した場合は重み1の画像を確保せず、逆深度と有効性を同じネイティブ走査で計算する。正の完全な矩形で重みを行・列積に分解できる場合は二段の積和を使う。逆深度から引いた共通の一次式は推定した勾配へ戻す。傾斜平面で残差の桁落ちを減らすための変数変換である。極端な逆深度スケール、動的重み、非分離支持は同じ推定量の局所集計を使う。完全な平面などRMSのモーメント差が数値誤差に近い場合は、RMSだけ近傍から再計算する。Linux x86で対応するビルドとCPUを使う場合は明示的なfma演算をCPU命令で実行する。スカラーの経路も同じ融合積和の意味を持つ。使用中の経路は `build_info()["wls_fma"]` に表示する。
- `cpp/radius_pca.cpp` は較正行列から列・行と2本の対角線方向に投影の上界を求め、行ごとの列範囲を絞る。skewを含む。球がカメラ面と交わる場合は全画面で距離を調べる。一様重みでは対応CPUで `cpp/radius_avx2.inc` の4点同時集計を選ぶ。距離判定はスカラーと同じ。Gaussian重み、非対応環境、`kernel="scalar"` はスカラー集計を使う。選択可能な命令セットは `build_info()` の `radius_pca_unweighted` で確認できる。球内点数は `Estimate.support_count`。
- 基本3F2Nは法線を出力配列へ直接書き込む。基本法線、3F2N+のスコア計算・候補選択、DDMの各反復は画像行単位でOpenMP並列化する。曲率だけで候補を選ぶモードは76,800画素以下でスコア計算と選択を直列実行する。DDMでは候補同士の距離を測る前に、各基本法線をその元画素の視線へ向ける。各反復で全行が前回の法線マップを参照し、次のマップの担当行へ書き込む。全行の完了後にマップを交換するため、各画素の候補評価順と反復間の依存関係を保てる。最終の向きはバインディングで各画素の視線に対して揃える。OpenMPを使うときは指定したスレッド数を上限とし、OpenMPなしのビルドでは直列に実行する。

## 資料・由来

- [不連続性を考慮した重み付きパッチ表面法線推定（PDF）](theory/weighted_patch_surface_normals_ja.pdf) · [TeX原本](theory/weighted_patch_surface_normals_ja.tex)。Downloadsの各 `(1)` 付きのファイルと同一。PDF SHA-256 `14c07674e4720583c4e78e7dbb414174a3277f073b32512de54197222f268292`。TeX SHA-256 `518bd006bdc24e1295f05d173b504cf0cf7c58d6da3f14bffa8b57b0a1f1bc37`。
- WLSの数値コア・参照・回帰テスト・人工形状は利用者提供の `patchnormals-0.1.0.tar.zst` を基にした。アーカイブのSHA-256は `2274eeb2d40b79a589498a6770847b80739b1a3230b176c36a3992e5bbe8d338`。元のMIT表記を保持する。提供された `weighted_patch_demo.ipynb` と `weighted_patch_report.html` は図と結果表示の参照。
- 可搬3F2Nコアの由来は `fed342cb0175b9c31bbaf4dfe34b6810b0b65661`。C++コアの該当3ファイルを取り込み、ライセンスを保持する。[3F2N fork](https://github.com/yuki-inaho/Three-Filters-to-Normal/tree/fed342cb0175b9c31bbaf4dfe34b6810b0b65661)
- 人工データと正解を並べるNotebookの構成は [rgbd_sceneflow_sandbox](https://github.com/yuki-inaho/rgbd_sceneflow_sandbox/tree/3c16272cb86fe7003b0802304de82ef9c5be7e5b) を参照した。
