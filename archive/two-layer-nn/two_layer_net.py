"""
2 層ニューラルネットワーク
構成: Affine1 → Relu → Affine2 → SoftmaxWithLoss

誤差逆伝播法で勾配を求めて学習する。
レイヤを OrderedDict で保持し、forward は順に、backward は逆順に呼ぶ。
"""

from collections import OrderedDict
from typing import Any, Dict

import numpy as np

from layers import Affine, Relu, SoftmaxWithLoss


class TwoLayerNet:
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        weight_init_std: float = 0.01,
    ):
        # ===== 重みの初期化 =====
        # W は標準正規 × 0.01 で小さい乱数、b は 0
        self.params: Dict[str, np.ndarray] = {
            "W1": weight_init_std * np.random.randn(input_size, hidden_size),
            "b1": np.zeros(hidden_size),
            "W2": weight_init_std * np.random.randn(hidden_size, output_size),
            "b2": np.zeros(output_size),
        }

        # ===== レイヤの生成 =====
        # OrderedDict で順序を保証 (forward は宣言順、backward は逆順で呼ぶ)
        self.layers: "OrderedDict[str, Any]" = OrderedDict()
        self.layers["Affine1"] = Affine(self.params["W1"], self.params["b1"])
        self.layers["Relu1"] = Relu()
        self.layers["Affine2"] = Affine(self.params["W2"], self.params["b2"])

        # 損失レイヤは別管理 (predict のときは通さない)
        self.last_layer = SoftmaxWithLoss()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """SoftmaxWithLoss を通す手前までの順伝播 (= ロジット)"""
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x: np.ndarray, t: np.ndarray) -> float:
        """予測 → softmax → 交差エントロピー誤差"""
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x: np.ndarray, t: np.ndarray) -> float:
        """正解率を計算"""
        y = self.predict(x)
        y_label = np.argmax(y, axis=1)
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        return float(np.sum(y_label == t) / x.shape[0])

    def gradient(self, x: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
        """
        誤差逆伝播法で全パラメータの勾配を求める。
        手順:
          1. forward を順番に呼ぶ (predict → loss)
          2. backward を逆順に呼ぶ
          3. Affine レイヤに保存された dW, db を取り出す
        """
        # 1. forward
        self.loss(x, t)

        # 2. backward
        dout: Any = self.last_layer.backward(1.0)
        for layer in reversed(self.layers.values()):
            dout = layer.backward(dout)

        # 3. 各 Affine レイヤから勾配を回収
        return {
            "W1": self.layers["Affine1"].dW,
            "b1": self.layers["Affine1"].db,
            "W2": self.layers["Affine2"].dW,
            "b2": self.layers["Affine2"].db,
        }
