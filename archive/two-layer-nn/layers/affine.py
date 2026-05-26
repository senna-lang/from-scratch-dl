"""
Affine レイヤ (全結合層)
順伝播: out = x @ W + b
逆伝播:
    dx = dout @ W.T
    dW = x.T @ dout
    db = sum(dout, axis=0)   (バッチ方向の総和)
"""

from typing import Optional

import numpy as np


class Affine:
    def __init__(self, W: np.ndarray, b: np.ndarray):
        # パラメータ (重み・バイアス)
        self.W = W
        self.b = b

        # 順伝播時の入力 x を保存 (逆伝播で dW = x.T @ dout に使う)
        self.x: Optional[np.ndarray] = None

        # 学習で使う各パラメータの勾配
        self.dW: Optional[np.ndarray] = None
        self.db: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.x is not None, "forward を先に呼ぶ必要がある"

        # 入力側へ流す勾配
        dx = dout @ self.W.T

        # パラメータ勾配 (このレイヤのインスタンスに保存しておく)
        # x: (N, in_dim),  dout: (N, out_dim)
        # dW: (in_dim, out_dim)
        self.dW = self.x.T @ dout
        # バイアスはバッチ方向に総和を取って (out_dim,) に潰す
        self.db = np.sum(dout, axis=0)

        return dx
