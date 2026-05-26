"""
数値微分による勾配計算 (中心差分法)
誤差逆伝播の検証 (gradient check) に使う。

数式: ∂f/∂x ≈ ( f(x+h) - f(x-h) ) / (2h)
"""

from typing import Callable

import numpy as np


def numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    """
    関数 f に対して、x の各要素についての偏微分を計算する。
    x は 1 次元/多次元どちらでも OK。x と同じ形の勾配配列を返す。
    """
    h = 1e-4
    grad = np.zeros_like(x)

    # np.nditer で多次元配列を1要素ずつ巡回する
    it = np.nditer(x, flags=["multi_index"], op_flags=[["readwrite"]])
    while not it.finished:
        idx = it.multi_index
        original = x[idx]

        # f(x + h)
        x[idx] = original + h
        fxh1 = f(x)

        # f(x - h)
        x[idx] = original - h
        fxh2 = f(x)

        # 中心差分
        grad[idx] = (fxh1 - fxh2) / (2 * h)

        # 値を元に戻す (このセル以外の偏微分計算に影響しないように)
        x[idx] = original
        it.iternext()

    return grad
