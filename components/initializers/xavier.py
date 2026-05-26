"""
Xavier 初期化 (Glorot 初期化) — sigmoid / tanh 系とセットで使う重み初期化

何をする初期化か:
    重み行列 W の各要素を、平均 0 / 標準偏差 sqrt(1 / n_in) のガウス分布から
    独立に sampling して埋める。n_in は「その層への入力ユニット数」。

    例) Dense(in_dim=784, out_dim=100) の場合:
        n_in = 784  →  std = sqrt(1 / 784) ≈ 0.0357
        W の中身は -0.10 〜 +0.10 付近に集まる小さな乱数の (784, 100) 行列。
        He より少しスケールが小さい (係数 1 vs 2 の差で std は 1/√2 倍)。

直感: なぜ標準偏差を sqrt(1 / n_in) にするか
    1. 各ニューロンへの入力は z = Σ w_i * x_i (n_in 個の積の和)
    2. x_i の分散を 1 と仮定すると、z の分散は n_in * Var(w)
    3. 層を重ねても z の分散が一定に保たれるためには Var(w) = 1 / n_in
       → std = sqrt(1 / n_in)
    4. sigmoid / tanh は **原点付近では線形に振る舞う**ので、上の前提
       (z の分散保存 ≒ x の分散保存) がそのまま成立する。
       → 入力分布が層を進んでも適度に広がったまま保たれる。

ざっくり覚え方:
    「**sigmoid / tanh は原点付近が線形なので、分散保存だけ気にすればよい**」

いつ使うか:
    sigmoid / tanh 系の活性化関数。古い NN や RNN の隠れ層など。

使わない方が良いケース:
    ReLU 系 → スケールが不足し、層を重ねるとアクティベーションが 0 に潰れる
              (活性化が半分死ぬぶんを補えていない)。He を使う。

補足: 厳密形 (Glorot 一様分布)
    本実装はガウス版だが、原論文では順伝播と逆伝播の両方を考慮した
        W ~ U(-sqrt(6/(n_in + n_out)), +sqrt(6/(n_in + n_out)))
    という一様分布版もある。実用上はガウス版でほぼ同等の挙動。

参考: Glorot & Bengio 2010 "Understanding the difficulty of training deep feedforward neural networks."
"""

import numpy as np


class XavierInitializer:
    def __call__(self, shape: tuple) -> np.ndarray:
        # 全結合層を想定し shape[0] = n_in (入力ユニット数) とする
        # 標準偏差 sqrt(1 / n_in) のガウス分布から (in_dim, out_dim) を sampling
        n_in = shape[0]
        return np.random.randn(*shape) * np.sqrt(1.0 / n_in)
