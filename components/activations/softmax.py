"""
Softmax 活性化関数 — 多クラス分類の出力層を「確率分布」に変える

何をする関数か:
    任意の実数ベクトル (logit) を「合計が 1 になる確率分布」に変換する。
    各要素は [0, 1] に押し込まれ、Σ y_i = 1 が保証される。
        forward:  y_i = exp(x_i) / Σ_j exp(x_j)
        backward: ヤコビアンを介した勾配伝播 (下で詳述)

    例) x = [2.0, 1.0, 0.1]                ← 3 クラスの logit (ロジット)
        exp(x) = [7.39, 2.72, 1.11]
        sum    = 11.22
        y = [0.659, 0.242, 0.099]            ← 確率分布 (合計 1.0)
        → 「クラス 0 の確率 66%, クラス 1 が 24%, クラス 2 が 10%」と読める

    なぜ exp を使うか:
        1. **負の logit も正の確率に変換できる** (exp は常に正)
        2. **大きい logit を相対的にもっと強調できる** (exp は急峻に増える)
           → 「自信のあるクラス」が際立つ
        3. **微分が綺麗** (後述)

数値安定化 (オーバーフロー対策):
    x = [1000, 1001, 1002] のような大きい logit が来ると exp(1000) で overflow。
    対策: **どの要素も最大値で引いてから exp する**:
        x' = x - max(x) = [-2, -1, 0]
        exp(x') = [0.135, 0.368, 1.0]
        → 確率分布は同じ。なぜなら exp(x - c) / Σ exp(x - c) = exp(x) / Σ exp(x)
          (定数倍 exp(-c) が分子分母で打ち消し合うため)
    本実装は forward 内で `x - np.max(x)` を最初に行うことでこれを実現。

何に使われるか:
    1. **多クラス分類の出力層** — MNIST (10 クラス), ImageNet (1000 クラス) など
    2. **attention 機構** — Transformer の attention weight は softmax で正規化
    3. **方策ネットワーク (RL)** — 行動選択の確率分布

弱点・注意点:
    1. **温度パラメータ T**: softmax(x / T) で「鋭さ」を調整できる。
       T → 0 で argmax 的 (one-hot), T → ∞ で一様分布。
    2. **クラスが互いに排他** という前提が入る (Σ y = 1)。
       マルチラベル分類 (1 サンプルに複数ラベル可) では sigmoid を各次元に使う。
    3. **損失関数とセット**: 通常は CrossEntropyLoss と組み合わせる。
       「Softmax + CrossEntropy」は微分が `y - t` で綺麗にキャンセルされ、
       実装上は backward を融合して書くと数値安定 & 高速。
       (本プロジェクトでは分離実装。融合版は archive/two-layer-nn/layers/
        softmax_with_loss.py 参照)

backward の式 (ヤコビアン):
    Softmax は ベクトル → ベクトル の変換なので、微分はヤコビアン行列:
        J_ij = ∂y_i / ∂x_j
             = y_i * (δ_ij - y_j)     (δ_ij はクロネッカーのデルタ)
    つまり対角成分は y_i(1 - y_i)、非対角は -y_i*y_j。
    上流から来た勾配 dy に対して dx = J^T · dy を計算する必要があるが、
    これを愚直に行列で書くと O(C²) で重い。
    効率化:
        dx_i = y_i * (dy_i - Σ_j(dy_j * y_j))
    sum_j(dy_j * y_j) を 1 回計算しておけば O(C) で済む。
    本実装はこの形式を採用。

セットで使う重み初期化:
    Softmax は最終層に置かれることが多く、その手前の Dense の重み初期化は
    He でも Xavier でも実用上問題ない (出力次元 = クラス数 ≪ 入力次元 なので
    スケール影響が小さい)。
"""

from typing import Optional

import numpy as np


class Softmax:
    def __init__(self) -> None:
        # backward で y(δ - y) ヤコビアンを計算するため forward 出力を保存する
        self.out: Optional[np.ndarray] = None
        self.params: dict = {}
        self.grads: dict = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            # バッチ入力 (N, C): 各サンプル (row) ごとに最大値を引いて
            # exp の overflow を防ぐ。確率分布の値は不変
            shifted = x - np.max(x, axis=1, keepdims=True)
            exp_x = np.exp(shifted)
            out = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        else:
            # 1D 入力 (C,): スカラー最大値を引くだけ
            shifted = x - np.max(x)
            exp_x = np.exp(shifted)
            out = exp_x / np.sum(exp_x)
        self.out = out
        return out

    def backward(self, dy: np.ndarray) -> np.ndarray:
        # softmax のヤコビアン J_ij = y_i (δ_ij - y_j) を効率的に適用:
        #   dx_i = y_i * (dy_i - Σ_j(dy_j * y_j))
        # ヤコビアンを陽に作ると O(C²) だが、内積項 Σ(dy*y) を共通化すると O(C)
        assert self.out is not None, "forward を先に呼ぶ必要がある"
        if dy.ndim == 2:
            # バッチ次元方向に和を取らず、サンプルごとの内積を計算
            sum_term = np.sum(dy * self.out, axis=1, keepdims=True)
        else:
            sum_term = np.sum(dy * self.out)
        return self.out * (dy - sum_term)
