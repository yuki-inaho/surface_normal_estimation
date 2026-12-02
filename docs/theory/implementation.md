# 理論式と公開APIの対応

どの量を推定し、どの条件で同じ法線になるかを方式別に示します。深度 $z$ は歪み補正済み画像の光軸方向の距離です。公開APIはmに換算し、画素 $p=(u,v)$ の光線を $r_p=K^{-1}[u,v,1]^T$、点を $P_p=z_p r_p$ とします。正面を向いた平面の出力は $(0,0,-1)$ です。一般に視線との内積が正なら符号を反転します。内積がちょうど0になる接平面では、視線だけから法線の符号は決まりません。

## 重み付き逆深度回帰（WLS）

観測 $q$ の画素オフセットを $d_q=q-p$、逆深度を $y_q=1/z_q$ と置きます。解く問題は、正の重みを持つ観測についての $\sum_q w_q(y_q-\beta-g^T d_q)^2$ の最小化です。切片 $\beta$ は回帰が推定した中心の逆深度です。中心に実測深度が必要ですが、その回帰重みは0でも構いません。[提供理論 §4・§11](weighted_patch_surface_normals_ja.pdf) · [任意支持での設計行列との比較](../../tests/test_patch_reference.py)

重み付き平均を $\bar d,\bar y$ とすると、$C=\sum w_q(d_q-\bar d)(d_q-\bar d)^T$、$b=\sum w_q(d_q-\bar d)(y_q-\bar y)$ から $Cg=b$ と $\beta=\bar y-g^T\bar d$ を求めます。正重み点が非共線で、$\lambda_{\min}(C)>\texttt{min_eigen_ratio}\,\lambda_{\max}(C)$、かつ $\beta>0$ のとき、カメラ向きの法線は次式です。

$$
m=K^T[g_u,g_v,\beta-u g_u-v g_v]^T,\qquad n=-m/\lVert m\rVert.
$$

$m^T r_p=\beta$ なので符号が決まります。無雑音の透視投影平面では逆深度が画素座標の一次式となり、同じ平面上の十分な支持点から勾配と法線を再現できます。曲面や境界をまたぐ支持については、その近傍で当てはめた法線です。[幾何とskewの検算](../../tests/test_patch_geometry.py)

`diagnostics=False` は同じWLSの法線と各画素の状態を求めます。一様重みのコンパクト出力では、支持点数を $N$ として $NC=N\sum dd^T-(\sum d)(\sum d)^T$ を使えます。欠測がある窓では有効な点だけを数えます。半径12画素以内では、画素オフセットから得られるこの整数行列と行列式を倍精度で正確に表現できます。固有値比を $k=\lambda_{\min}/\lambda_{\max}$ とすると $\det C/(\operatorname{tr} C)^2=k/(1+k)^2$ です。実装はこの比から安定な窓を選び、判定境界や極端なスケールでは診断付きと共通の解法で状態を決めます。全画素が有効な一様窓では画素座標の共分散が窓の形だけで決まり、逆深度の和と二つの一次モーメントから回帰できます。[矩形窓の比較テスト](../../tests/test_compact_rectangle.py)

| 理論の量 | パッケージでの指定・単位 |
|---|---|
| 空間重み | `spatial_sigma` は等方Gaussianの幅（画素）。異方的な分布や不規則な支持は `offsets` と離散値 `spatial_weights` で指定。 |
| 値差の重み | `range_sigma` 指定時は $\exp[-(y_q-y_p)^2/(2\sigma_r^2)]$。$\sigma_r$ は m⁻¹。 |
| 画素信頼度・対ごとの重み | `confidence[q]` と `pair_weights[v,u,k]` を乗算。オフセット番号 $k$ の順は指定順。重み0の観測は回帰から除外。 |
| 経路重み | `path_sigma` は m⁻¹、`path_tau` は無次元。上下左右の有効辺の費用 $(\Delta y/\sigma_{edge})^2$ を、中心から各軸の外側にだけ進む経路上で加算。最小費用 $D$ の重みは $\exp(-D/\tau)$。 |
| 品質量 | `patch.residual_rms` は逆深度残差の重み付きRMS（m⁻¹）、`condition` は $\lambda_{max}/\lambda_{min}$、`effective_samples` は $(\sum w)^2/\sum w^2$。`weight_sum` は入力重みの共通倍率を除いた後の総和。実効標本数は重みの集中度を表し、独立観測数や成功確率を表す量ではない。 |

DPは、有効画素を通る外接正方形内の単調経路を調べます。欠測は通れません。信頼度0やステンシル外のオフセットは、そこを中継する経路を遮りません。核に渡す指数は $D/\tau$ の形で直接集計でき、1σの辺を一度だけ越えると $\tau=0.5$ では重みが $e^{-2}$ になります。[経路の全列挙と重みの回帰テスト](../../tests/test_patch_reference.py)

提供理論§11の基本構成は空間・値差・経路の重みを併用します。組み込みの `wls-gaussian` は空間重みを、`wls-path` は空間と経路の重みを使います。§11の構成は `WeightedPatch(EstimatorConfig(spatial_sigma=1.5, range_sigma=0.03, path_sigma=0.025, path_tau=1.0))` のように選べます。これらの値は設定例です。辺費用の予備勾配は0に固定しています。理論§10の高次回帰・一般光線・任意変換は拡張の議論です。現在の組み込みWLSが解くのはピンホール画像の一次逆深度回帰です。[設定と利用例](../usage.md) · [矩形・直接経路の全診断量比較](../../tests/test_rectangular_kernel.py)

## 3F2Nと不連続部の候補選択

基本3F2Nはゼロスキューのカメラを用い、逆深度の左右・上下差分（またはSobel）から法線の $x,y$ 成分に比例する値を得ます。周囲8点のうち、3D差分の $\Delta z\ne0$ を満たす点から $n_z=-(n_x\Delta x+n_y\Delta y)/\Delta z$ を求め、中央値または平均で集約して正規化します。FDの勾配には十字5画素、Sobelには3×3すべての有効深度が必要です。一定深度の内部では勾配0から正面法線を返し、画像の外周1画素は無効です。[Fanほか §III](https://arxiv.org/html/2005.08165v3#S3) · [平面・定数画像のテスト](../../tests/test_filters.py)

| モード | この実装で選ぶ候補と規則 | 原著・著者実装との関係 |
|---|---|---|
| `3f2n+` | 各画素で水平・垂直の絶対二階差分に傾斜による補正を掛けて平均する。中心・上・左・右・下の有効候補から最小スコアを選ぶ。 | 著者のMATLABデモに対応。論文式(14)は斜めを含む方向を扱う。MATLABの境界はゼロ延長で、この実装は外周の基本法線を無効にする。 |
| `3f2n+corr` | 3×3で中心より遠い点数 $F$ と近い点数 $N$ を数え、$d=\lvert F-N\rvert/(F+N)$ を不連続度として**最小化**する。深度の同値は数えず、有効近傍がすべて同値なら0。候補は中心と周囲8点。 | Kendall型の係数は式(18)に対応。論文の選択は**最大化**であり、移植元とは候補が異なる。公開プリセットの係数はKendall。 |
| `3f2n+ddm` | 曲率で選んだ初期法線を固定し、各反復で前回の中心・周囲8点の法線から局所費用を最小にする候補を選ぶ。 | 式(20)–(22)をもとにした移植元の同期更新。基本法線は候補距離の計算前に各元画素の視線に向ける。 |

DDMの中心 $p$ で候補 $c$ の費用は $\sigma\lVert a_p-c\rVert+\lambda\,k_p\sum_q(1-d_q)\lVert n_q-c\rVert$ です。$a_p$ は曲率で選んだ法線、$k_p$ は中心の曲率スコア、$n_q$ は前回の有効近傍法線です。実装はこの局所費用を比較し、全画素の更新後に次の反復へ進みます。反復回数は `ddm_iterations` で指定します。σとλを同じ正の定数で拡大しても、候補の順位は変わりません。[Yangほか §III](https://arxiv.org/html/2312.07964v1#S3) · [著者のMATLABデモ](https://github.com/jw11yang/Three-Filters-to-Normal-Plus-Revisiting-Discontinuity-Discrimination-in-Depth-to-Normal-Translation/blob/f014d6eafa4bcb66ae41c15e8d479949467a1903/matlab_code/demo.m#L60-L89) · [移植元の設計](https://github.com/yuki-inaho/Three-Filters-to-Normal/tree/fed342cb0175b9c31bbaf4dfe34b6810b0b65661/docs) · [DDMの独立計算](../../tests/test_ddm_orientation.py)

## 深度微分・DAG・接線外積

`d2nt` の入力微分は光軸深度の中央差分です。$z_u,z_v$ からカメラ向き法線に比例するベクトルを求めます。$s$ は $K_{01}$ のskewです。

$$
(f_x z_u,\ s z_u+f_y z_v,\ -z-(u-c_x)z_u-(v-c_y)z_v).
$$

`d2nt-dag` は各軸の前後差分を、その側の隣接画素の4近傍絶対ラプラシアンで重み付けします。両方を計算できるときは $\exp(-L/\tau)$ を正規化し、ラプラシアンの差が `dag_cutoff_m` を超えると平滑な側だけを使います。閾値と温度はm単位です。片側のスコアだけが有効ならその側を用い、片方の軸でも両側とも欠けると無効です。著者コードの選択肢 `DLF-alpha` に対応し、著者コードの既定は軸ごとの `1D-DLF` です。公開モードは原著§III-A/Bまでを扱い、§III-CのMRF法線改良は含みません。[Fengほか §III](https://arxiv.org/html/2304.12031#S3) · [著者の実装](https://github.com/fengyi233/depth-to-normal-translator/blob/a6821d51f4e9c6f30a99f3d25a22db44d22d7a07/d2nt/filters.py#L74-L128)

`cross-product` は逆投影した左右の点から $P_R-P_L$、上下の点から $P_D-P_U$ を作り、その外積を正規化して視線に向けます。中心と4近傍の深度が必要です。滑らかな面の厳密微分については深度微分と同じ接平面を与えます。有限の画素間隔、段差、欠測では推定値が異なり得ます。[接線による検算](../../tests/test_filters.py)

## 球半径PCA

中心 $P_p$ の支持は $\lVert P_q-P_p\rVert\le r$ を満たす全有効点（中心を含む）です。画素幅固定の窓や最近傍点数による選別は使いません。重みは一様、または `depth_sigma_m` 指定時は光軸深度差のGaussianです。支持内の重み付き重心と共分散を計算し、昇順の固有値 $\lambda_0,\lambda_1,\lambda_2$ のうち最小固有値の固有ベクトルを法線とします。支持3点以上、$\lambda_2>0$、$(\lambda_1-\lambda_0)/\lambda_2>\texttt{min_gap}$ を要求し、この比を平面度として返します。[全点探索・退化のテスト](../../tests/test_radius.py)

探索範囲は球を囲む画像上の上界です。たとえば、球内の $Q=P+\delta$ は $u_Q-u_P=(f_x\delta_x+s\delta_y-(u_P-c_x)\delta_z)/Q_z$ を満たします。$z_p>r$ なら $Q_z\ge z_p-r$ とCauchy–Schwarzを用いて上界を得られます。縦軸と2本の対角方向も使って行ごとの探索範囲を絞り、その中で3D距離を判定します。$z_p\le r$ では全画像が候補です。Holzerほかはorganized point cloudに対する適応近傍と積分画像を扱う関連研究です。このパッケージの閉球支持は、公開APIの距離定義から直接求めています。[Holzerほか](https://doi.org/10.1109/IROS.2012.6385999) · [実装](../../cpp/radius_pca.cpp)

## 数値回帰で確認できる例

| 入力 | 検証する性質 |
|---|---|
| 1.5 mの定数深度、11×11、3F2NのSobel | 4モードすべてで内部81画素の法線が厳密に $(0,0,-1)$ になる。 |
| 5×5の既知平面、中心の深度だけ $10^{-24}$ m、中心の信頼度0 | 自由切片は1 m⁻¹、勾配は $(0.125,-0.0625)$ m⁻¹/画素。中心の重みを $10^{-60}$ にした場合も、観測順を変えて切片・勾配・残差を照合する。 |
| 3×3の逆深度段差、片側の3画素だけ1つの境界を通る | 指数が4なら総重みは $6+3e^{-4}$。辺費用の二乗だけを計算すると浮動小数点範囲を超える設定でもこの値を再現する。 |
| 同じ深度・半径・Gaussian幅を同じ正数倍にした球PCA | $10^{-170},10^{-90},10^{90},10^{170}$ 倍の入力で支持点数・単位法線・平面度が基準スケールの全点探索と一致する。 |
| 同一直線上の3D点、または視線を含む平面上の非共線点 | 直線では最小固有ベクトルが一意に決まらず無効。後者では法線は有効で、視線との内積が0になり得る。 |

結合したパッケージ、NumPy参照、ネイティブ計算の該当テストは、リポジトリ直下で実行できます。5シーンを全方式で比較した図と表は[人工データの評価](../../reports/README.md)にあります。

```bash
uv run --locked --all-extras pytest -q tests/test_patch_reference.py tests/test_patch_geometry.py \
  tests/test_rectangular_kernel.py tests/test_filters.py tests/test_ddm_orientation.py tests/test_radius.py
```
