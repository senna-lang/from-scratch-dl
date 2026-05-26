"""
Network クラスの最小実行例
- 合成データ (8 次元 / 3 クラス) で 2 層 MLP を学習する
- 学習前後の accuracy を表示するだけのスクリプト
- 実行: `python examples/quickstart.py` (リポジトリルートから)
"""

import sys
from pathlib import Path

# examples/ から実行されても components/ と network.py を見つけられるように
# リポジトリルートを sys.path に追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from components.activations import ReLU, Softmax
from components.initializers import HeInitializer
from components.layers import Dense
from components.losses import CrossEntropyLoss
from components.optimizers import Adam
from network import Network


def main() -> None:
    # 再現性のために seed 固定
    np.random.seed(42)

    # 1) sklearn の手書き数字データセットを読み込む (MNIST の縮小版)
    #    - 1,797 サンプル, 8x8 ピクセル = 64 特徴, 10 クラス (0-9)
    #    - return_X_y=True で (X, t) のタプルを直接受け取る
    X, t = load_digits(return_X_y=True)

    # 2) 特徴量を [0, 1] に正規化 (元データは 0-16 の整数値)
    #    正規化しないと初期 loss が大きく、学習が不安定になる
    X = X / 16.0

    n_features = X.shape[1]       # 64 (= 8x8 ピクセル)
    n_classes = int(t.max()) + 1  # 10 (0-9 の数字)

    # 3) train / test に 8:2 で分割。stratify=t でクラス比を保つ
    X_train, X_test, t_train, t_test = train_test_split(
        X, t, test_size=0.2, random_state=42, stratify=t,
    )

    # 4) Network を組み立てる
    #    layers は順番にそのまま forward される
    #    initializer を Dense に渡すと重み初期化方式を差し替えられる
    he = HeInitializer()
    net = Network(
        layers=[
            Dense(n_features, 32, initializer=he),
            ReLU(),
            Dense(32, n_classes, initializer=he),
            Softmax(),
        ],
        loss=CrossEntropyLoss(),
        optimizer=Adam(lr=0.005),
    )

    # 5) 学習前の精度
    acc_before = net.evaluate(X_test, t_test)
    print(f"accuracy (before training): {acc_before:.3f}")

    # 6) ミニバッチ SGD で訓練
    net.fit(X_train, t_train, epochs=50, batch_size=32)

    # 7) 学習後の精度
    acc_after = net.evaluate(X_test, t_test)
    print(f"accuracy (after  training): {acc_after:.3f}")

    # 8) 単発推論の例
    sample = X_test[:5]
    pred = net.predict(sample)
    print(f"predict(X_test[:5]) -> {pred}  (truth: {t_test[:5]})")


if __name__ == "__main__":
    main()
