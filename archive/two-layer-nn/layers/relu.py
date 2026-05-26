"""
ReLU レイヤ
順伝播: out = max(0, x)   (x > 0 ならそのまま、x <= 0 なら 0)
逆伝播: x > 0 の要素は dout をそのまま流し、x <= 0 の要素は 0 に潰す
"""


class Relu:
    def __init__(self):
        # 順伝播時に x <= 0 だった位置を True にしたマスクを保存
        self.mask = None

    def forward(self, x):
        # x <= 0 の位置は True (= 後段で 0 に潰す対象)
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        # x <= 0 だった位置の勾配はゼロ (= ReLU は死んだまま)
        dout[self.mask] = 0
        return dout
