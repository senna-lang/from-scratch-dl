"""
掛け算ノード(乗算レイヤ)
順伝播: out = x * y
逆伝播: 上流の微分に「もう片方の入力」を掛けて流す
"""


class MulLayer:
    def __init__(self):
        # 逆伝播で「相方の値」として使うので、順伝播時の入力を保持する
        self.x = None
        self.y = None

    def forward(self, x, y):
        self.x = x
        self.y = y
        return x * y

    def backward(self, dout):
        # ∂L/∂x = dout * y,  ∂L/∂y = dout * x
        dx = dout * self.y
        dy = dout * self.x
        return dx, dy
