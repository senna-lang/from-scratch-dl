import os
import sys

# 親ディレクトリをパスに追加（common/ や dataset/ を参照するため）
sys.path.append(os.pardir)

import pickle

from common.functions import sigmoid, softmax
from dataset.mnist import load_mnist

import numpy as np

# ==================================================
# MNISTデータの形状確認
# ==================================================
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=False)

print(x_train.shape)  # (60000, 784) — 訓練画像60000枚、28×28=784ピクセルを1次元に展開
print(t_train.shape)  # (60000,)     — 訓練ラベル（0〜9の正解数字）
print(x_test.shape)  # (10000, 784) — テスト画像10000枚
print(t_test.shape)  # (10000,)     — テストラベル


# ==================================================
# テストデータを取得する関数
# ==================================================
def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(
        normalize=True,  # ピクセル値を0.0〜1.0に正規化（0〜255 → 0.0〜1.0）
        flatten=True,  # 28×28の画像を784の1次元ベクトルに展開
        one_hot_label=False,  # ラベルは数字そのまま（3, 7 など）。Trueだと[0,0,0,1,0,...] 形式
    )
    return x_test, t_test  # 推論なのでテストデータだけ返す


# ==================================================
# 学習済みの重みをファイルから読み込む関数
# ==================================================
def init_network():
    with open("sample_weight.pkl", "rb") as f:
        # networkは辞書型: {"W1": ..., "b1": ..., "W2": ..., "b2": ..., "W3": ..., "b3": ...}
        network = pickle.load(f)
    return network


# ==================================================
# 3層ニューラルネットワークで推論する関数
# ==================================================
def predict(network, x):
    # --- 重み(W)とバイアス(b)を取り出す ---
    W1, W2, W3 = network["W1"], network["W2"], network["W3"]
    b1, b2, b3 = network["b1"], network["b2"], network["b3"]

    # --- 1層目: 入力(784) → 隠れ層1(50) ---
    # x(784) · W1(784×50) → a1(50)  ← ここで「接する次元784」が一致
    a1 = np.dot(x, W1) + b1
    #　NOTE: 層を重ねる ＝ 行列の線形変換を重ねるということ
    # 線形変換は何回やっても最終的な行列は１回の変換行列で表現可能
    # そこで非線形の活性化関数を各層に入れることで層を重ねて複雑なパターンを表現可能に
    z1 = sigmoid(a1)  # 活性化関数を通して非線形に

    # --- 2層目: 隠れ層1(50) → 隠れ層2(100) ---
    # z1(50) · W2(50×100) → a2(100) ← ここで「接する次元50」が一致
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)

    # --- 3層目: 隠れ層2(100) → 出力(10) ---
    # z2(100) · W3(100×10) → a3(10) ← ここで「接する次元100」が一致
    a3 = np.dot(z2, W3) + b3
    y = softmax(a3)  # 出力を確率分布に変換（10個の合計が1.0になる）

    return y  # 各数字(0〜9)である確率


# ==================================================
# メイン処理: テストデータ全件で正解率を計算
# ==================================================
x, t = get_data()  # x: (10000, 784), t: (10000,)
network = init_network()  # 学習済み重みを読み込み

accuracy_cnt = 0
for i in range(len(x)):
    y = predict(network, x[i])  # x[i]は784次元ベクトル1枚 → yは10次元の確率ベクトル
    p = np.argmax(y)  # 最も確率の高いインデックス = ネットワークの予測（0〜9）
    if p == t[i]:  # 予測と正解ラベルが一致していれば正解
        accuracy_cnt += 1

print("Accuracy:" + str(float(accuracy_cnt) / len(x)))  # 正解率を表示
