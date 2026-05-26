"""
He 初期化 (Kaiming 初期化) — ReLU 系の活性化関数とセットで使う重み初期化

何をする初期化か:
    重み行列 W の各要素を、平均 0 / 標準偏差 sqrt(2 / n_in) のガウス分布から
    独立に sampling して埋める。n_in は「その層への入力ユニット数」。

    例) Dense(in_dim=784, out_dim=100) の場合:
        n_in = 784  →  std = sqrt(2 / 784) ≈ 0.0505
        W の中身は -0.15 〜 +0.15 付近に集まる小さな乱数の (784, 100) 行列。
        (具体値: 約 68% の重みが [-0.05, +0.05]、95% が [-0.10, +0.10] に収まる)

直感: なぜ標準偏差を sqrt(2 / n_in) にするか
    1. 各ニューロンへの入力は z = Σ w_i * x_i (n_in 個の積の和)
    2. x_i の分散を 1 と仮定すると、z の分散は n_in * Var(w)
    3. 層を重ねても z の分散が爆発/消失しないようにするには Var(w) = 1 / n_in
       が必要 (Xavier 初期化の理屈)
    4. しかし ReLU は負の入力を 0 に潰すので、活性化後は実質「半分のニューロン
       しか発火しない」状態になる。分散が半分に減ってしまう。
    5. これを補うため、Var(w) を 2 倍 = 2 / n_in にする。
       → std = sqrt(2 / n_in)

ざっくり覚え方:
    「**ReLU は半分死ぬから、その分エネルギーを倍にして撃ち込む**」

いつ使うか:
    ReLU / Leaky ReLU / ELU / GELU など、片側を潰すタイプの活性化関数。
    現代の DL では迷ったらまず He を試す。

使わない方が良いケース:
    sigmoid / tanh 系の活性化関数 → スケールが強すぎて飽和する。Xavier を使う。

参考: He et al. 2015 "Delving Deep into Rectifiers..."
"""

import numpy as np


class HeInitializer:
    def __call__(self, shape: tuple) -> np.ndarray:
        # 全結合層を想定し shape[0] = n_in (入力ユニット数) とする
        # 標準偏差 sqrt(2 / n_in) のガウス分布から (in_dim, out_dim) を sampling
        n_in = shape[0]
        return np.random.randn(*shape) * np.sqrt(2.0 / n_in)
