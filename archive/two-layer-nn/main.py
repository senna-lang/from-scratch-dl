"""
2 層ニューラルネットの動作確認・学習デモ
(ゼロから作る Deep Learning ch5 相当)

実行例:
    python main.py

内容:
    1. MulLayer / AddLayer の計算グラフデモ (りんご/みかんの買い物)
    2. TwoLayerNet の勾配チェック (誤差逆伝播 vs 数値微分)
    3. 合成データで学習ループを回し、損失と正解率の推移を表示
"""

import os
import sys

import numpy as np

# リポジトリルートを sys.path に追加して optimizer パッケージを読めるようにする
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from layers import AddLayer, MulLayer
from numerical_gradient import numerical_gradient
from optimizer import SGD, AdaGrad, Adam, Momentum, RMSProp
from two_layer_net import TwoLayerNet


# ============================================================
# 1. 計算グラフデモ (MulLayer + AddLayer)
# ============================================================
def demo_buying_fruits() -> None:
    """りんご2個 + みかん3個 + 消費税10% の計算グラフを順伝播 / 逆伝播"""
    apple, apple_num = 100, 2
    orange, orange_num = 150, 3
    tax = 1.1

    # レイヤの生成
    mul_apple = MulLayer()
    mul_orange = MulLayer()
    add_apple_orange = AddLayer()
    mul_tax = MulLayer()

    # forward
    apple_price = mul_apple.forward(apple, apple_num)
    orange_price = mul_orange.forward(orange, orange_num)
    all_price = add_apple_orange.forward(apple_price, orange_price)
    price = mul_tax.forward(all_price, tax)

    # backward
    dprice = 1
    dall_price, dtax = mul_tax.backward(dprice)
    dapple_price, dorange_price = add_apple_orange.backward(dall_price)
    dorange, dorange_num = mul_orange.backward(dorange_price)
    dapple, dapple_num = mul_apple.backward(dapple_price)

    print("=== 1. 計算グラフデモ (MulLayer + AddLayer) ===")
    print(f"  price       : {int(price)}")
    print(f"  dApple      : {dapple}")
    print(f"  dApple_num  : {int(dapple_num)}")
    print(f"  dOrange     : {dorange}")
    print(f"  dOrange_num : {int(dorange_num)}")
    print(f"  dTax        : {dtax}")


# ============================================================
# 2. 勾配チェック (誤差逆伝播 vs 数値微分)
# ============================================================
def gradient_check() -> None:
    """
    誤差逆伝播で求めた勾配と、数値微分で求めた勾配の差を比較する。
    両者がほぼ一致 (差が 1e-6 以下) なら実装は正しい。
    """
    np.random.seed(0)
    net = TwoLayerNet(input_size=4, hidden_size=8, output_size=3)

    # ダミーデータ (バッチサイズ 5, 入力 4 次元, クラス数 3)
    x = np.random.randn(5, 4)
    t = np.zeros((5, 3))
    t[np.arange(5), np.random.randint(0, 3, size=5)] = 1

    # 誤差逆伝播による勾配
    grad_backprop = net.gradient(x, t)

    # 数値微分による勾配 (W1 だけ比較)
    # net.params["W1"] と Affine レイヤ内の self.W は同じ ndarray を参照しているため、
    # 直接書き換えれば forward 計算に反映される
    W1_original = net.params["W1"].copy()

    def loss_for_W1(W: np.ndarray) -> float:
        net.params["W1"][...] = W
        return net.loss(x, t)

    grad_numerical = numerical_gradient(loss_for_W1, W1_original.copy())
    # 値を元に戻しておく
    net.params["W1"][...] = W1_original

    diff = float(np.average(np.abs(grad_backprop["W1"] - grad_numerical)))

    print("\n=== 2. 勾配チェック (誤差逆伝播 vs 数値微分) ===")
    print(f"  W1 平均絶対誤差: {diff:.3e}  (1e-6 以下なら OK)")


# ============================================================
# 3. 学習デモ (合成データ)
# ============================================================
def _make_dataset() -> tuple:
    """2 次元 3 クラスのガウス分布データを合成。各クラス 100 点ずつ"""
    n_per_class = 100
    centers = np.array([[0.0, 0.0], [2.0, 2.0], [-2.0, 2.0]])
    x = np.vstack([c + 0.5 * np.random.randn(n_per_class, 2) for c in centers])
    t_idx = np.repeat(np.arange(3), n_per_class)
    t = np.zeros((x.shape[0], 3))
    t[np.arange(x.shape[0]), t_idx] = 1
    perm = np.random.permutation(x.shape[0])
    return x[perm], t[perm]


def train_demo(optimizer, name: str, iters: int = 500, log_every: int = 50) -> float:
    """
    指定された optimizer で 3 クラス分類を学習し、最終正解率を返す。
    optimizer は update(params, grads) を持つ任意のオブジェクト。
    """
    # 公平な比較のため、データと重み初期化のシードを固定
    np.random.seed(42)
    x, t = _make_dataset()

    np.random.seed(0)  # 重み初期化用
    net = TwoLayerNet(input_size=2, hidden_size=16, output_size=3)

    batch_size = 32

    print(f"\n=== 3. 学習デモ (optimizer = {name}) ===")
    print("  iter |   loss   | accuracy")
    print("  -----+----------+---------")

    np.random.seed(123)  # ミニバッチ抽出用
    for i in range(iters):
        idx = np.random.choice(x.shape[0], batch_size, replace=False)
        x_batch, t_batch = x[idx], t[idx]

        # 勾配計算 → optimizer に更新を委譲
        grads = net.gradient(x_batch, t_batch)
        optimizer.update(net.params, grads)

        if i % log_every == 0 or i == iters - 1:
            loss = net.loss(x, t)
            acc = net.accuracy(x, t)
            print(f"  {i:4d} | {loss:.4f}  |  {acc * 100:5.1f}%")

    final_acc = net.accuracy(x, t)
    print(f"  最終正解率: {final_acc * 100:.1f}%")
    return final_acc


def compare_optimizers() -> None:
    """主要オプティマイザを同条件で並べて比較"""
    optimizers = [
        ("SGD     ", SGD(lr=0.1)),
        ("Momentum", Momentum(lr=0.1, momentum=0.9)),
        ("AdaGrad ", AdaGrad(lr=0.1)),
        ("RMSProp ", RMSProp(lr=0.01, decay_rate=0.99)),
        ("Adam    ", Adam(lr=0.01)),
    ]
    results = []
    for name, opt in optimizers:
        acc = train_demo(opt, name.strip())
        results.append((name, acc))

    print("\n=== 4. オプティマイザ比較サマリ ===")
    print(f"  {'optimizer':<10} | 最終正解率")
    print("  " + "-" * 26)
    for name, acc in results:
        print(f"  {name:<10} | {acc * 100:5.1f}%")


if __name__ == "__main__":
    demo_buying_fruits()
    gradient_check()
    compare_optimizers()
