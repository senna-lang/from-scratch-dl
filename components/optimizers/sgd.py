"""
SGD: Stochastic Gradient Descent (確率的勾配降下法)

更新式:
    W ← W - lr * dL/dW

特徴:
    - 最もシンプルなオプティマイザ。
    - 損失面が等方的でないと zigzag して収束が遅くなる。
    - 学習率 lr のチューニングが結果を大きく左右する。
"""

from typing import Dict

import numpy as np


class SGD:
    def __init__(self, lr: float = 0.01) -> None:
        # lr: 学習率。1 ステップで勾配方向にどれだけ進むか
        self.lr = lr

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        # 各パラメータを勾配と逆方向に lr だけ動かす
        for key in params.keys():
            params[key] -= self.lr * grads[key]
