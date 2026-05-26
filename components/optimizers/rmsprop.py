"""
RMSProp: Root Mean Square Propagation

更新式:
    h ← ρ h + (1 - ρ) * dL/dW ⊙ dL/dW       (指数移動平均)
    W ← W - lr * dL/dW / (sqrt(h) + ε)

特徴:
    - AdaGrad の「h が単調増加して学習が止まる」問題を、
      指数移動平均 (decay rate ρ) に置き換えることで解消。
    - 古い勾配の影響は徐々に薄れ、最近の勾配の大きさに学習率を合わせる。
    - 非定常な目的関数 (例: RNN, 強化学習) で安定して動くことが多い。
"""

from typing import Dict, Optional

import numpy as np


class RMSProp:
    def __init__(
        self,
        lr: float = 0.01,
        decay_rate: float = 0.99,
        eps: float = 1e-7,
    ) -> None:
        self.lr = lr
        # decay_rate (ρ): 過去の二乗勾配をどれだけ残すか (0.9〜0.99 が典型)
        self.decay_rate = decay_rate
        self.eps = eps
        self.h: Optional[Dict[str, np.ndarray]] = None

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        if self.h is None:
            self.h = {key: np.zeros_like(val) for key, val in params.items()}

        for key in params.keys():
            # 指数移動平均で h を更新
            self.h[key] *= self.decay_rate
            self.h[key] += (1 - self.decay_rate) * grads[key] * grads[key]
            # AdaGrad 同様、要素ごとに学習率を調整
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + self.eps)
