# from-scratch-dl

## ディレクトリ構成

```
.
├── network.py              # 任意層 MLP 本体 (forward / backward / fit / evaluate)
├── components/
│   ├── layers/             # Dense, Dropout, BatchNorm
│   ├── activations/        # ReLU, Sigmoid, Softmax
│   ├── losses/             # CrossEntropyLoss, MSE
│   ├── optimizers/         # SGD, Momentum, AdaGrad, RMSprop, Adam
│   └── initializers/       # He, Xavier
├── examples/
│   ├── quickstart.py                  # sklearn digits で 2 層 MLP を学習
│   └── hyperparameter_optimization.py # ランダムサーチでハイパラ探索
├── basics/                 # パーセプトロン / NumPy 入門ノート
└── archive/                # 章ごとの素朴な実装スナップショット (学習履歴)
```

## クイックスタート

```bash
pip install numpy scikit-learn
python examples/quickstart.py
```

実行例 (sklearn digits, 2 層 MLP):

```
accuracy (before training): 0.092
accuracy (after  training): 0.972
predict(X_test[:5]) -> [6 9 3 7 2]  (truth: [6 9 3 7 2])
```

## 使い方

```python
import numpy as np
from components.activations import ReLU, Softmax
from components.initializers import HeInitializer
from components.layers import Dense
from components.losses import CrossEntropyLoss
from components.optimizers import Adam
from network import Network

he = HeInitializer()
net = Network(
    layers=[
        Dense(64, 32, initializer=he),
        ReLU(),
        Dense(32, 10, initializer=he),
        Softmax(),
    ],
    loss=CrossEntropyLoss(),
    optimizer=Adam(lr=0.005),
    weight_decay=1e-4,  # 任意: L2 正則化
)

net.fit(X_train, t_train, epochs=50, batch_size=32)
print(net.evaluate(X_test, t_test))
```

## コンポーネントのインターフェース

新しい層や最適化手法を追加する場合は、以下の規約に従う:

- **Layer**: `forward(x) -> y` / `backward(dy) -> dx` / `params: dict` / `grads: dict`
- **Loss**: `forward(y, t) -> loss` / `backward() -> dy`
- **Optimizer**: `update(params: dict, grads: dict)`

`Network` は optimizer を layer ごとに `deepcopy` するので、
Adam の m/v など内部 state を持つ optimizer も安全に使える。

