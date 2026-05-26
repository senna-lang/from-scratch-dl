"""
Dropout レイヤ
(参考: Srivastava et al. 2014  /  「ゼロから作る Deep Learning」6.4.3)

目的:
    学習中にニューロンの一部をランダムに「無効化」して、特定のニューロン
    どうしの共適応 (co-adaptation) を防ぐ。これによって過学習が抑えられ、
    アンサンブル学習と似た正則化効果が得られる。

順伝播 (学習時):
    mask = random(*x.shape) > p     # 各要素ごとに True/False をサンプリング
    out  = x * mask                 # False の位置は 0 に潰す

順伝播 (推論時):
    out = x * (1 - p)               # 学習時に期待値が (1-p) 倍になっていた
                                    # ぶんを、推論時にスケールで合わせる

逆伝播:
    dx = dout * mask                # 順伝播で 0 に潰した位置は勾配も 0
                                    # 通過させた位置はそのまま流す

備考:
    本実装は「ゼロから作る Deep Learning」と同じ "scale-at-test" 方式。
    現代のフレームワーク (PyTorch, TF) は逆に学習時に 1/(1-p) でスケール
    する "inverted dropout" を採用しているが、数学的には等価。
"""

from typing import Optional

import numpy as np


class Dropout:
    def __init__(self, dropout_ratio: float = 0.5) -> None:
        # ドロップする確率 p (0.5 が定番、入力層では 0.2 程度にすることも)
        assert 0.0 <= dropout_ratio < 1.0, "dropout_ratio は [0, 1) の範囲"
        self.dropout_ratio = dropout_ratio

        # 順伝播で「通過させた位置」を True にしたマスク
        # backward でこのマスクを再利用するので保存しておく
        self.mask: Optional[np.ndarray] = None

    # Dropout は学習可能パラメータを持たないので、optimizer.update から呼ばれても
    # no-op になるよう params / grads は空 dict を返す
    @property
    def params(self) -> dict:
        return {}

    @property
    def grads(self) -> dict:
        return {}

    def forward(self, x: np.ndarray, train_flg: bool = True) -> np.ndarray:
        if train_flg:
            # 各要素ごとに一様乱数を引き、閾値より大きいニューロンだけ通す
            # → 期待として (1 - p) の割合のニューロンが残る
            self.mask = np.random.rand(*x.shape) > self.dropout_ratio
            return x * self.mask
        else:
            # 推論時: 学習中に期待値が (1 - p) 倍になっていたぶんを補正
            # (= 学習時と推論時で出力の期待値を揃えるためのスケーリング)
            return x * (1.0 - self.dropout_ratio)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # forward が学習モードで走っていることを前提
        assert self.mask is not None, "学習時 forward を先に呼ぶ必要がある"

        # 順伝播で 0 に潰した位置は勾配も 0
        # 通過した位置は dout をそのまま流す (= y = x の微分なので恒等)
        return dout * self.mask
