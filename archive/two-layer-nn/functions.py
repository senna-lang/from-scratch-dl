"""
学習や順伝播で使う共通関数
- softmax: ロジット → 確率分布 (オーバーフロー対策つき)
- cross_entropy_error: 交差エントロピー誤差 (バッチ対応)
"""

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    """
    ロジット x を確率分布に変換する。
    オーバーフロー防止のため、各サンプルの最大値を引いてから exp を取る。
    """
    if x.ndim == 2:
        # バッチ入力: (N, C)
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    # 1 次元入力: (C,)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def cross_entropy_error(y: np.ndarray, t: np.ndarray) -> float:
    """
    交差エントロピー誤差 L = -1/N * Σ t_i * log(y_i)
    - y: softmax 出力 (確率)
    - t: 教師ラベル (one-hot または index)
    log(0) 対策に微小値 1e-7 を足す。
    """
    if y.ndim == 1:
        # 1 サンプルでも 2 次元として扱えるよう整形
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    # one-hot を index 表現に変換 (one-hot のとき t と y の size が一致する)
    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0]
    # 正解クラスの確率 y[i, t_i] だけ取り出して log を取る
    return float(-np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size)
