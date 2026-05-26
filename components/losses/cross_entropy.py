"""
CrossEntropyLoss
- forward(y, t) -> 平均交差エントロピー誤差 (スカラー)
- backward() -> 入力 y に対する勾配 (Softmax 出力との差分を仮定した形)
- t は one-hot / index ラベルどちらでも受ける
- y はあらかじめ Softmax を通した確率分布である前提
"""

from typing import Optional

import numpy as np


class CrossEntropyLoss:
    def __init__(self) -> None:
        # backward で y と t が必要なので保存する
        self.y: Optional[np.ndarray] = None
        self.t: Optional[np.ndarray] = None
        # ラベル形式 (one-hot / index) を backward で再現する
        self._t_was_one_hot: bool = False

    def forward(self, y: np.ndarray, t: np.ndarray) -> float:
        # 1 サンプル入力でもバッチ次元を持つ形に揃える
        if y.ndim == 1:
            y = y.reshape(1, y.size)
            t = t.reshape(1, t.size) if t.ndim != 0 else t.reshape(1)

        # one-hot を index 表現に変換
        self._t_was_one_hot = t.size == y.size and t.ndim == y.ndim
        if self._t_was_one_hot:
            t = t.argmax(axis=1)

        self.y = y
        self.t = t

        batch_size = y.shape[0]
        # 正解クラスの確率だけ取り出して log を取る (0 割回避に 1e-7)
        return float(-np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size)

    def backward(self) -> np.ndarray:
        assert self.y is not None and self.t is not None, "forward を先に呼ぶ必要がある"
        batch_size = self.y.shape[0]
        dx = self.y.copy()
        # 正解クラスの位置から 1 を引く (Softmax + CrossEntropy 合成の標準形)
        dx[np.arange(batch_size), self.t] -= 1
        dx /= batch_size
        return dx
