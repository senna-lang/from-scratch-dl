"""
ReLU (Rectified Linear Unit) 活性化関数 — 現代 DL のデファクト活性化

何をする関数か:
    入力の負の部分をすべて 0 で潰し、正の部分はそのまま通す。
        forward:  y = max(0, x)
        backward: dy が来たとき、forward で 0 にした位置だけ勾配も 0 にする
                  (それ以外の位置は dy をそのまま流す = 恒等関数の微分は 1)

    例) x = [-2, -0.5, 0, 1, 3]
        y = [ 0,  0,   0, 1, 3]   ← 負は切り捨て

    グラフ:
              y
              ↑
              │      ╱
              │    ╱
              │  ╱
        ──────●──────→ x
              │  (x≤0 で y=0、x>0 で y=x)

なぜ使われるか (sigmoid/tanh に勝った理由):
    1. **計算が cheap** — `max(0, x)` だけ。exp も log も要らない。GPU で爆速。
    2. **勾配消失しにくい** — 正の領域では微分が常に 1 なので、層を深くしても
       勾配が 0 に潰れない (sigmoid は深層で勾配がほぼ 0 になり学習不能)。
    3. **疎な活性化** — 半分のニューロンが死ぬ (= 0 を出す) ことで自然な
       特徴選択が起きる。表現がコンパクトになる。

弱点 (Dying ReLU 問題):
    一度 x ≤ 0 に入ると勾配が 0 → 二度と更新されない「死んだニューロン」が
    生まれる。学習率が高すぎると一気に死ぬことがある。
    対策: Leaky ReLU (x < 0 でも傾き 0.01 を持たせる) や ELU など。

セットで使う重み初期化:
    He 初期化 (`HeInitializer`) を使うこと。
    Xavier だとスケール不足でアクティベーションが 0 に潰れていく。

backward 実装メモ:
    forward で「どこを 0 にしたか」を self.mask に bool 配列で保存しておき、
    backward では同じマスクで dy を 0 にするだけ。微分の計算なし。
"""

from typing import Optional

import numpy as np


class ReLU:
    def __init__(self) -> None:
        # forward で「x <= 0 だった位置」を True にしたマスクを保存し
        # backward で同じ位置の勾配を 0 にする
        self.mask: Optional[np.ndarray] = None
        # 学習可能パラメータを持たない activation でも optimizer ループから
        # 一様に扱えるように空 dict を公開しておく
        self.params: dict = {}
        self.grads: dict = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        # 負の位置を True にしたマスクを記録 (backward で使う)
        self.mask = x <= 0
        out = x.copy()
        # マスク位置を 0 に潰す。それ以外は x のまま (恒等)
        out[self.mask] = 0
        return out

    def backward(self, dy: np.ndarray) -> np.ndarray:
        assert self.mask is not None, "forward を先に呼ぶ必要がある"
        dx = dy.copy()
        # forward で 0 にした位置は勾配も 0 (このルートは情報を通さなかった)
        # それ以外の位置は dy をそのまま流す (y = x の微分は 1 なので dx = dy)
        dx[self.mask] = 0
        return dx
