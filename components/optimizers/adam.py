"""
Adam: Adaptive Moment Estimation
(Kingma & Ba, 2014. https://arxiv.org/abs/1412.6980)

考え方:
    Momentum (1 次モーメント) と RMSProp (2 次モーメント) の良いとこ取り。

更新式 (ステップ t):
    m_t ← β1 * m_{t-1} + (1 - β1) * g
    v_t ← β2 * v_{t-1} + (1 - β2) * g ⊙ g
    バイアス補正:
        m_hat = m_t / (1 - β1^t)
        v_hat = v_t / (1 - β2^t)
    W ← W - lr * m_hat / (sqrt(v_hat) + ε)

実装メモ:
    本コードは「ゼロから作る Deep Learning」と同じく、
    バイアス補正を学習率側にまとめた等価式
        lr_t = lr * sqrt(1 - β2^t) / (1 - β1^t)
        W ← W - lr_t * m_t / (sqrt(v_t) + ε)
    を使う。計算量がわずかに減るだけで、結果は理論式と同じ。

特徴:
    - 学習率にあまり敏感でなく、デフォルト値 (lr=0.001) で大抵動く。
    - ディープラーニング実務でのデファクト。迷ったらまず Adam。
"""

from typing import Dict, Optional

import numpy as np


class Adam:
    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        # beta1: 1 次モーメント (m) の減衰率。Momentum の α に相当
        self.beta1 = beta1
        # beta2: 2 次モーメント (v) の減衰率。RMSProp の ρ に相当
        self.beta2 = beta2
        self.eps = eps

        # 経過ステップ数 (バイアス補正に使う)
        self.iter = 0
        # 1 次モーメント (勾配の指数移動平均)
        self.m: Optional[Dict[str, np.ndarray]] = None
        # 2 次モーメント (勾配二乗の指数移動平均)
        self.v: Optional[Dict[str, np.ndarray]] = None

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        if self.m is None or self.v is None:
            self.m = {key: np.zeros_like(val) for key, val in params.items()}
            self.v = {key: np.zeros_like(val) for key, val in params.items()}

        self.iter += 1
        # バイアス補正を学習率側に取り込んだ実効学習率
        lr_t = (
            self.lr
            * np.sqrt(1.0 - self.beta2 ** self.iter)
            / (1.0 - self.beta1 ** self.iter)
        )

        for key in params.keys():
            # 1 次モーメント (勾配そのものの EMA)
            self.m[key] += (1 - self.beta1) * (grads[key] - self.m[key])
            # 2 次モーメント (勾配二乗の EMA)
            self.v[key] += (1 - self.beta2) * (grads[key] ** 2 - self.v[key])
            # パラメータ更新
            params[key] -= lr_t * self.m[key] / (np.sqrt(self.v[key]) + self.eps)
