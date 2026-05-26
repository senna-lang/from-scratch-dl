"""
Sigmoid レイヤ
順伝播: out = 1 / (1 + exp(-x))
逆伝播: dout * out * (1 - out)   (シグモイドの微分の閉じた形)
"""

from typing import Optional

import numpy as np


class Sigmoid:
    def __init__(self):
        # 逆伝播で out * (1 - out) を計算するため、forward の出力を保存
        self.out: Optional[np.ndarray] = None

    def forward(self, x):
        out = 1.0 / (1.0 + np.exp(-x))
        self.out = out
        return out

    def backward(self, dout):
        # シグモイドの微分: y * (1 - y)  (y は順伝播の出力)
        assert self.out is not None, "forward を先に呼ぶ必要がある"
        return dout * (1.0 - self.out) * self.out
