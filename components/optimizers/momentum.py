"""
Momentum / Nesterov Accelerated Gradient (NAG)

Momentum:
    速度 v に過去の勾配方向を蓄積させ、慣性を持たせる。
    v ← α v - lr * dL/dW
    W ← W + v

    α (momentum) は通常 0.9。
    SGD と比べ zigzag が緩和され、谷を素早く下れる。

Nesterov:
    「先読み」してから勾配を評価する変形。実装上は等価な書き換えを用いる。
    v ← α v - lr * dL/dW
    W ← W + α v - lr * dL/dW
    収束が Momentum よりさらに速くなることが多い。
"""

from typing import Dict, Optional

import numpy as np


class Momentum:
    def __init__(self, lr: float = 0.01, momentum: float = 0.9) -> None:
        self.lr = lr
        self.momentum = momentum
        # 速度 v は最初の update 時に params と同じ形で初期化する
        self.v: Optional[Dict[str, np.ndarray]] = None

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        if self.v is None:
            # ゼロ初期化された速度ベクトルを準備
            self.v = {key: np.zeros_like(val) for key, val in params.items()}

        for key in params.keys():
            # 速度を更新: 過去の v を α 倍残しつつ、新しい勾配を引く
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            # パラメータを速度方向に進める
            params[key] += self.v[key]


class Nesterov:
    """
    Nesterov Accelerated Gradient.
    数式上の「先読み」を等価な形で書き換えた実装 (Bengio らの定式化)。
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.9) -> None:
        self.lr = lr
        self.momentum = momentum
        self.v: Optional[Dict[str, np.ndarray]] = None

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        if self.v is None:
            self.v = {key: np.zeros_like(val) for key, val in params.items()}

        for key in params.keys():
            # 通常の momentum 更新
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            # 先読み補正: α^2 * v_prev に相当する分を余分に進める
            params[key] += self.momentum * self.momentum * self.v[key]
            params[key] -= (1 + self.momentum) * self.lr * grads[key]
