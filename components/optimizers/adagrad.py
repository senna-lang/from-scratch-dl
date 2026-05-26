"""
AdaGrad: Adaptive Gradient

更新式:
    h ← h + dL/dW ⊙ dL/dW          (要素ごとに二乗を加算)
    W ← W - lr * dL/dW / (sqrt(h) + ε)

特徴:
    - パラメータごとに「これまでの勾配の大きさ」で学習率を割り引く。
    - よく動いた重みは小さく、めったに動かない重みは大きく学習する。
    - h は単調増加するため、学習が進むほど更新量が小さくなり、
      最終的に学習が止まってしまう弱点がある (→ RMSProp で改善)。
"""

from typing import Dict, Optional

import numpy as np


class AdaGrad:
    def __init__(self, lr: float = 0.01, eps: float = 1e-7) -> None:
        self.lr = lr
        # eps: ゼロ除算回避用の微小値
        self.eps = eps
        # 過去勾配の二乗和を保持する変数
        self.h: Optional[Dict[str, np.ndarray]] = None

    def update(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
    ) -> None:
        if self.h is None:
            self.h = {key: np.zeros_like(val) for key, val in params.items()}

        for key in params.keys():
            # 累積二乗勾配
            self.h[key] += grads[key] * grads[key]
            # 学習率を sqrt(h) で要素ごとに割って適応的に減衰
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + self.eps)
