"""
足し算ノード(加算レイヤ)
順伝播: out = x + y
逆伝播: 加算の偏微分は両方 1 なので、上流の微分をそのまま両方へ流す
"""


class AddLayer:
    def __init__(self):
        # AddLayer は状態を持たない (逆伝播で入力値を使わない)
        pass

    def forward(self, x, y):
        return x + y

    def backward(self, dout):
        # ∂L/∂x = dout * 1,  ∂L/∂y = dout * 1
        dx = dout * 1
        dy = dout * 1
        return dx, dy
