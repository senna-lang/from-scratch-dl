"""
Sigmoid 活性化関数 — 入力を [0, 1] に押し込む S 字曲線

何をする関数か:
    任意の実数を 0 から 1 の間に圧縮する「確率らしい値」に変換する。
        forward:  y = 1 / (1 + exp(-x))
        backward: dy * y * (1 - y)   ← y 自身を使って微分を表せるのが美点

    例) x = -∞    →  y → 0
        x = -2    →  y ≈ 0.12
        x =  0    →  y = 0.5     (中心)
        x = +2    →  y ≈ 0.88
        x = +∞    →  y → 1

    グラフ:
              y
              ↑
            1 │           ────
              │        ╱
          0.5 ┤───────●
              │    ╱
            0 │ ────              ────→ x
              │  -3  0  +3

何に使われるか:
    1. **二値分類の出力層** — モデルの出力を「クラス 1 である確率」に変換
       (例: 「このメールはスパム確率 0.87」)
    2. **ゲート機構** — LSTM や GRU の「忘却ゲート」「入力ゲート」など、
       0〜1 の係数で情報の流量を制御する用途
    3. **昔の隠れ層** — 2010 年代初頭までは隠れ層活性化の主流だった

弱点 (なぜ隠れ層では ReLU に置き換わったか):
    1. **勾配消失**: y * (1 - y) の最大値は 0.25 (y=0.5 のとき)。
       層を 10 個重ねると勾配が (0.25)^10 ≈ 10⁻⁶ に減衰し、深層で学習不能。
    2. **飽和**: |x| が 5 を超えると y がほぼ 0 か 1 で勾配がほぼ 0 になる。
       初期化や正規化を失敗すると即詰む。
    3. **出力が 0 中心でない**: 常に正の値を返すので、次の層の入力も常に正
       → 勾配の更新方向が偏る (zig-zag 問題)。Tanh はこの欠点だけは無い。

セットで使う重み初期化:
    Xavier 初期化 (`XavierInitializer`)。He だとスケールが強すぎて飽和する。

backward の式が綺麗な理由:
    y = 1 / (1 + e^-x) を x で微分すると、不思議と y(1 - y) になる。
    導出: y = (1 + e^-x)^-1
          dy/dx = -(1 + e^-x)^-2 * (-e^-x)
                = e^-x / (1 + e^-x)^2
                = [(1 + e^-x) - 1] / (1 + e^-x)^2
                = 1/(1 + e^-x) - 1/(1 + e^-x)^2
                = y - y^2
                = y(1 - y)
    → forward の出力 y を保存しておけば、backward では x すら要らない。
"""

from typing import Optional

import numpy as np


class Sigmoid:
    def __init__(self) -> None:
        # backward で y * (1 - y) を計算するため forward 出力を保存する
        # (sigmoid の微分は出力 y 自身だけで表現できるので x は不要)
        self.out: Optional[np.ndarray] = None
        self.params: dict = {}
        self.grads: dict = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        # 1 / (1 + exp(-x)) で 0〜1 の範囲に圧縮
        self.out = 1.0 / (1.0 + np.exp(-x))
        return self.out

    def backward(self, dy: np.ndarray) -> np.ndarray:
        assert self.out is not None, "forward を先に呼ぶ必要がある"
        # チェーンルール: dx = dy * (dy/dx) = dy * y * (1 - y)
        return dy * self.out * (1.0 - self.out)
