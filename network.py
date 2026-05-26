"""
Network: 任意層 MLP 本体クラス
- Network(layers, loss, optimizer) で構築
- .forward(x) -> y      : 各 layer.forward を順に適用
- .backward()           : loss から逆伝播し各 layer の grads を更新
- .predict(X) -> argmax : 推論モードで forward して argmax
- .fit(X, t, epochs, batch_size) : mini-batch SGD で訓練
- .evaluate(X, t) -> accuracy

layer の interface:
    forward(x) -> y, backward(dy) -> dx, params: dict, grads: dict
loss の interface:
    forward(y, t) -> loss, backward() -> dy
optimizer の interface:
    update(params: dict, grads: dict)
"""

import copy
from typing import Any, List

import numpy as np


class Network:
    def __init__(
        self,
        layers: List[Any],
        loss: Any,
        optimizer: Any,
        weight_decay: float = 0.0,
    ) -> None:
        # layer / loss / optimizer はすべて呼び出し側から差し替え可能にする
        self.layers = layers
        self.loss_fn = loss
        # optimizer は m / v のような内部 state を持つので layer ごとに独立した
        # instance を持たせる。呼び出し側が渡したものを「テンプレ」として deepcopy。
        self.optimizer = optimizer
        self._layer_optimizers: List[Any] = [copy.deepcopy(optimizer) for _ in layers]
        # L2 重み減衰係数。0.0 なら正則化なしの通常学習
        # 学習時に grads['W'] += weight_decay * params['W'] を加える
        self.weight_decay = weight_decay

    def forward(self, x: np.ndarray) -> np.ndarray:
        # layer を先頭から順番に通す
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self) -> None:
        # loss から逆方向に流す。各 layer の backward は grads を更新する副作用を持つ
        dy = self.loss_fn.backward()
        for layer in reversed(self.layers):
            dy = layer.backward(dy)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # クラス分類タスク前提: 最終出力の argmax をクラス予測として返す
        y = self.forward(X)
        return np.argmax(y, axis=1)

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        epochs: int,
        batch_size: int,
    ) -> None:
        n_samples = X.shape[0]
        for _ in range(epochs):
            # 毎 epoch インデックスをシャッフルして mini-batch SGD
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = indices[start : start + batch_size]
                x_batch = X[batch_idx]
                t_batch = t[batch_idx]

                # 1. 順伝播
                y = self.forward(x_batch)
                # 2. 損失計算 (内部に y, t を保存し backward 用に使う)
                self.loss_fn.forward(y, t_batch)
                # 3. 逆伝播 (各 layer.grads が埋まる)
                self.backward()
                # 4. weight decay (L2 正則化): grads['W'] に λ * W を加える
                #    - grads["W"] を「データ勾配 + L2 ペナルティの勾配」に書き換えるだけ
                #    - この時点では params["W"] (= 重み本体) はまだ何も変わっていない
                #    - bias と BatchNorm の gamma/beta には適用しない (慣習)
                if self.weight_decay > 0.0:
                    for layer in self.layers:
                        if "W" in layer.params:
                            layer.grads["W"] = (
                                layer.grads["W"]
                                + self.weight_decay * layer.params["W"]
                            )

                # 5. optimizer で各 layer のパラメータを更新 ← ★ ここで実際に重みが変わる ★
                #    - opt.update(params, grads) の中で params[key] -= lr * ... が走り、
                #      params は dict 参照渡しなので layer.params["W"], ["b"] が in-place で更新される
                #    - SGD なら W -= lr * grad、Adam なら 1次/2次モーメントを使った更新式と、
                #      optimizer ごとに具体ロジックは違う (詳細は components/optimizers/*.py 参照)
                #    - params が空の layer (Dropout / activation) は no-op になる
                for layer, opt in zip(self.layers, self._layer_optimizers):
                    if layer.params:
                        opt.update(layer.params, layer.grads)

    def evaluate(self, X: np.ndarray, t: np.ndarray) -> float:
        # 教師ラベルが one-hot なら index に変換してから比較する
        preds = self.predict(X)
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        return float(np.mean(preds == t))
