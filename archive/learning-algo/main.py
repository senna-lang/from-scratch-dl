# coding: utf-8
import os
import sys

sys.path.append(os.pardir)  # 親ディレクトリのファイルをインポートするための設定
from common.functions import *  # sigmoid, softmax, cross_entropy_error, sigmoid_grad などをインポート
from common.gradient import numerical_gradient  # 数値微分による勾配計算関数

import numpy as np


class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        """
        2層ニューラルネットワークの初期化
        input_size:  入力層のニューロン数(例: MNISTなら784)
        hidden_size: 隠れ層のニューロン数
        output_size: 出力層のニューロン数(例: MNISTなら10)
        weight_init_std: 重みの初期値のスケール(標準偏差)
        """
        # 学習対象のパラメータを辞書で一元管理する
        self.params = {}
        # W1: 入力層→隠れ層の重み。標準正規分布をweight_init_std倍してスケールを小さくする
        #     (大きすぎるとシグモイドが飽和して勾配が消失するため)
        self.params["W1"] = weight_init_std * np.random.randn(input_size, hidden_size)
        # b1: 隠れ層のバイアス。ゼロ初期化が定番
        self.params["b1"] = np.zeros(hidden_size)
        # W2: 隠れ層→出力層の重み
        self.params["W2"] = weight_init_std * np.random.randn(hidden_size, output_size)
        # b2: 出力層のバイアス
        self.params["b2"] = np.zeros(output_size)

    def predict(self, x):
        """
        順伝播(推論)。入力 x から出力 y(各クラスの確率)を計算する
        """
        # 現在のパラメータを取り出す(可読性のためのローカル変数化)
        W1, W2 = self.params["W1"], self.params["W2"]
        b1, b2 = self.params["b1"], self.params["b2"]

        # --- 第1層 ---
        a1 = np.dot(x, W1) + b1  # アフィン変換: 入力に重みを掛けてバイアスを足す
        z1 = sigmoid(a1)  # 活性化関数(シグモイド)で非線形化

        # --- 第2層 ---
        a2 = np.dot(z1, W2) + b2  # 隠れ層の出力に重みを掛けてバイアスを足す
        y = softmax(a2)  # ソフトマックスで確率分布に変換(合計1)

        return y

    # x:入力データ, t:教師データ
    def loss(self, x, t):
        """
        損失関数の値を返す。交差エントロピー誤差を使用
        """
        y = self.predict(x)  # まず順伝播で予測値を計算
        return cross_entropy_error(y, t)  # 予測 y と正解 t の誤差を計算

    def accuracy(self, x, t):
        """
        認識精度を計算する
        """
        y = self.predict(x)  # 順伝播で予測確率を得る
        y = np.argmax(
            y, axis=1
        )  # 各サンプルで最も確率の高いクラスのインデックス(予測ラベル)
        t = np.argmax(t, axis=1)  # one-hot表現の正解ラベルをインデックスに変換

        # 予測が正解と一致した割合を返す
        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    # x:入力データ, t:教師データ
    def numerical_gradient(self, x, t):
        """
        数値微分でパラメータの勾配を計算する(動作確認用。低速)
        """
        # 損失をパラメータの関数として見た無名関数
        # (numerical_gradient 内部でパラメータが微小変化したときの損失を計算するため)
        loss_W = lambda W: self.loss(x, t)

        # 各パラメータごとに数値微分を実行
        grads = {}
        grads["W1"] = numerical_gradient(loss_W, self.params["W1"])
        grads["b1"] = numerical_gradient(loss_W, self.params["b1"])
        grads["W2"] = numerical_gradient(loss_W, self.params["W2"])
        grads["b2"] = numerical_gradient(loss_W, self.params["b2"])
        return grads

    def gradient(self, x, t):
        """
        誤差逆伝播法で勾配を高速に計算する(学習で実際に使う方)
        """
        W1, W2 = self.params["W1"], self.params["W2"]
        b1, b2 = self.params["b1"], self.params["b2"]
        grads = {}

        batch_num = x.shape[0]  # バッチサイズ。後で勾配をバッチ平均にするために使う

        # === forward(順伝播)===
        # 勾配計算に必要な中間値(a1, z1, y)を保持しておく
        a1 = np.dot(x, W1) + b1  # 第1層のアフィン変換
        z1 = sigmoid(a1)  # 第1層の活性化
        a2 = np.dot(z1, W2) + b2  # 第2層のアフィン変換
        y = softmax(a2)  # 出力(softmax確率)

        # === backward(逆伝播)===
        # softmax + cross_entropy の組み合わせは ∂L/∂a2 = (y - t) と非常にシンプルになる
        # batch_num で割って「1サンプルあたり」の勾配にする
        dy = (y - t) / batch_num

        # 第2層パラメータの勾配
        # ∂L/∂W2 = z1^T · dy(チェーンルール)
        grads["W2"] = np.dot(z1.T, dy)
        # ∂L/∂b2 = dy をバッチ方向に足し合わせる
        grads["b2"] = np.sum(dy, axis=0)

        # 第1層への逆伝播
        dz1 = np.dot(dy, W2.T)  # z1 まで誤差を伝播(Affineレイヤの逆)
        da1 = sigmoid_grad(a1) * dz1  # シグモイドの微分を掛けて a1 まで戻す

        # 第1層パラメータの勾配
        grads["W1"] = np.dot(x.T, da1)  # ∂L/∂W1 = x^T · da1
        grads["b1"] = np.sum(da1, axis=0)  # ∂L/∂b1

        return grads
