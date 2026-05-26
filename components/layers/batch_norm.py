"""
Batch Normalization レイヤ
目的:
    各層の入力分布を「ミニバッチごとに平均 0・分散 1」へ正規化し、
    そのあとスケール (gamma) とシフト (beta) で再パラメータ化する。
    こうすることで、

      - 学習が高速化する (大きな学習率を使える)
      - 重みの初期値に対する依存が小さくなる
      - 過学習を抑える効果がある (Dropout の代わりにもなり得る)

順伝播 (学習時):
    mu  = mean(x, axis=0)              # ミニバッチごとの平均  (D,)
    var = mean((x - mu)^2, axis=0)     # ミニバッチごとの分散  (D,)
    xn  = (x - mu) / sqrt(var + eps)   # 正規化 (平均 0, 分散 1)
    out = gamma * xn + beta            # スケール & シフトで再パラメータ化

順伝播 (推論時):
    学習中に指数移動平均で蓄積した running_mean / running_var を使う。
    こうすればミニバッチに依存しない決定的な出力になる。

逆伝播:
    計算グラフを 1 ノードずつ巻き戻して dx を求める (実装は __backward を参照)。
    パラメータ勾配 dgamma, dbeta はインスタンスに保存しておき、外部の
    optimizer から取り出して更新する。
"""

from typing import Optional

import numpy as np


class BatchNormalization:
    def __init__(
        self,
        gamma: np.ndarray,
        beta: np.ndarray,
        momentum: float = 0.9,
        running_mean: Optional[np.ndarray] = None,
        running_var: Optional[np.ndarray] = None,
    ) -> None:
        # 学習可能パラメータ
        # gamma: スケール (初期値 1 を渡すのが典型)
        # beta : シフト  (初期値 0 を渡すのが典型)
        self.gamma = gamma
        self.beta = beta

        # 推論時に使う running 統計量の更新係数 (0.9 が定番)
        # 新しい統計量への寄与は (1 - momentum) になる
        self.momentum = momentum

        # 4 次元 (Conv 出力) と 2 次元 (全結合出力) の両方を受け取れるよう、
        # 入力の元形状を覚えておいて出力で復元する
        self.input_shape: Optional[tuple] = None

        # 推論時に使う統計量 (指数移動平均で更新)
        # None のときは forward の中で 0 ベクトルとして初期化される
        self.running_mean = running_mean
        self.running_var = running_var

        # 逆伝播で使う中間データ (forward で詰めて backward で参照する)
        self.batch_size: Optional[int] = None
        self.xc: Optional[np.ndarray] = None     # x - mu
        self.xn: Optional[np.ndarray] = None     # 正規化後の値
        self.std: Optional[np.ndarray] = None    # sqrt(var + eps)

        # パラメータ勾配 (optimizer から参照する)
        self.dgamma: Optional[np.ndarray] = None
        self.dbeta: Optional[np.ndarray] = None

        # 0 割を避ける小さな定数 (書籍の実装に合わせて 1e-7)
        self.eps: float = 1e-7

    # ------------------------------------------------------------
    # optimizer 互換 API: params / grads を dict で公開する
    # Network.fit は layer.params / layer.grads を optimizer.update に渡すので、
    # ここで gamma/beta を辞書として見せる
    # ------------------------------------------------------------
    @property
    def params(self) -> dict:
        return {"gamma": self.gamma, "beta": self.beta}

    @property
    def grads(self) -> dict:
        # backward を呼ぶ前は None の可能性があるが、optimizer.update は
        # backward 後に呼ばれる前提なのでここでは Optional のまま渡す
        return {"gamma": self.dgamma, "beta": self.dbeta}

    # ------------------------------------------------------------
    # forward / backward の公開 API
    # ------------------------------------------------------------
    def forward(self, x: np.ndarray, train_flg: bool = True) -> np.ndarray:
        # Conv 層の出力 (N, C, H, W) も扱えるよう、2 次元に潰してから処理
        self.input_shape = x.shape
        if x.ndim != 2:
            N = x.shape[0]
            x = x.reshape(N, -1)

        out = self._forward(x, train_flg)

        # 入力と同じ形状に戻して返す
        return out.reshape(*self.input_shape)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # forward と同じく、2 次元に揃えてから処理して最後に形を戻す
        if dout.ndim != 2:
            N = dout.shape[0]
            dout = dout.reshape(N, -1)

        dx = self._backward(dout)
        assert self.input_shape is not None
        return dx.reshape(*self.input_shape)

    # ------------------------------------------------------------
    # 内部実装 (2 次元の x を前提)
    # ------------------------------------------------------------
    def _forward(self, x: np.ndarray, train_flg: bool) -> np.ndarray:
        # 初回呼び出し時に running_mean / running_var を 0 で初期化
        # (特徴次元 D の長さに合わせる)
        if self.running_mean is None or self.running_var is None:
            _, D = x.shape
            self.running_mean = np.zeros(D)
            self.running_var = np.zeros(D)

        if train_flg:
            # --- 学習時: ミニバッチ統計量で正規化 ---
            mu = x.mean(axis=0)                  # (D,) バッチごとの平均
            xc = x - mu                          # 平均を引いた中心化済み入力
            var = np.mean(xc ** 2, axis=0)       # (D,) バッチごとの分散
            std = np.sqrt(var + self.eps)        # 標準偏差 (0 割回避)
            xn = xc / std                        # 正規化結果 (平均 0, 分散 1)

            # backward で使う中間結果を保存
            self.batch_size = x.shape[0]
            self.xc = xc
            self.xn = xn
            self.std = std

            # 推論時用の running 統計量を指数移動平均で更新
            # new = momentum * old + (1 - momentum) * batch
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            # --- 推論時: 学習中に蓄積した running 統計量を使う ---
            xc = x - self.running_mean
            xn = xc / np.sqrt(self.running_var + self.eps)

        # 正規化後にスケール & シフトを掛けて表現力を取り戻す
        out = self.gamma * xn + self.beta
        return out

    def _backward(self, dout: np.ndarray) -> np.ndarray:
        # forward が走っていることを前提とする
        assert self.xc is not None
        assert self.xn is not None
        assert self.std is not None
        assert self.batch_size is not None

        # out = gamma * xn + beta から、まず beta と gamma の勾配を取り出す
        dbeta = dout.sum(axis=0)              # beta はそのまま足されているのでバッチ方向に和
        dgamma = np.sum(self.xn * dout, axis=0)  # gamma は xn と掛かっているので xn * dout の和

        # 以降は xn = xc / std を計算グラフに従って巻き戻していく
        dxn = self.gamma * dout                       # d(out)/d(xn)
        dxc = dxn / self.std                          # xn = xc / std の xc 経由
        dstd = -np.sum((dxn * self.xc) / (self.std ** 2), axis=0)  # std 経由
        dvar = 0.5 * dstd / self.std                  # std = sqrt(var + eps) の var 経由

        # var = mean(xc^2) の xc 経由の寄与を加算
        # (2 * xc / N) * dvar
        dxc += (2.0 / self.batch_size) * self.xc * dvar

        # xc = x - mu より、x 経由と mu 経由の 2 経路がある
        dmu = np.sum(dxc, axis=0)
        dx = dxc - dmu / self.batch_size

        # パラメータ勾配を保存 (optimizer がここから取り出して使う)
        self.dgamma = dgamma
        self.dbeta = dbeta

        return dx
