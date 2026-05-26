"""
Softmax + 交差エントロピー誤差を 1 レイヤに統合したもの
順伝播: y = softmax(x),  L = cross_entropy(y, t)
逆伝播: dx = (y - t) / batch_size   (シンプルな差分! これが統合する御利益)

注: Softmax と CrossEntropy を別々に逆伝播するより、まとめて (y - t) と
    解析的に簡約できる。これが「Softmax-with-Loss」を 1 つのレイヤとして
    扱う最大の理由。
"""

from typing import Optional

import numpy as np

from functions import cross_entropy_error, softmax


class SoftmaxWithLoss:
    def __init__(self):
        # 順伝播の中間値を保存
        self.loss: Optional[float] = None    # 損失 (スカラー)
        self.y: Optional[np.ndarray] = None  # softmax の出力 (確率分布)
        self.t: Optional[np.ndarray] = None  # 教師ラベル (one-hot または index)

    def forward(self, x: np.ndarray, t: np.ndarray) -> float:
        self.t = t
        self.y = softmax(x)
        loss = cross_entropy_error(self.y, self.t)
        self.loss = loss
        return loss

    def backward(self, dout: float = 1.0) -> np.ndarray:
        # dout は API 互換のため受け取るが、SoftmaxWithLoss は最終層なので
        # 通常は 1.0 のまま使う (損失自身の微分)
        del dout
        assert self.y is not None and self.t is not None, "forward を先に呼ぶ必要がある"

        batch_size = self.y.shape[0]

        # 教師データが one-hot 表現か index 表現かで分岐
        if self.t.size == self.y.size:
            # one-hot: 単純な差分
            dx = (self.y - self.t) / batch_size
        else:
            # index 表現: 正解クラスの位置だけ 1 を引く
            dx = self.y.copy()
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size

        return dx
