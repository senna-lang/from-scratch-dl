"""
ハイパーパラメータ最適化 (ランダムサーチ)
- 参考: 斎藤康毅『ゼロから作る Deep Learning』ch06/hyperparameter_optimization.py
- 対数一様分布から学習率 lr と重み減衰係数 weight_decay を引いて
  N 回学習を回し、val accuracy で順位づけする
- グリッドサーチより効率的とされる (Bergstra & Bengio, 2012)
- 実行: `python examples/hyperparameter_optimization.py` (リポジトリルートから)
"""

import sys
from pathlib import Path

# examples/ から実行されても components/ と network.py を見つけられるように
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from components.activations import ReLU, Softmax
from components.initializers import HeInitializer
from components.layers import Dense
from components.losses import CrossEntropyLoss
from components.optimizers import SGD
from network import Network


# ============================================================
# 1. データ準備: 学習可能な合成データ (32 次元 / 10 クラス)
#    元コードは MNIST 500 サンプルを使うが、本プロジェクトには
#    MNIST loader が無いので代わりに線形分離に近いガウス混合を作る
# ============================================================
def build_dataset(
    n_per_class: int = 80,
    n_features: int = 32,
    n_classes: int = 10,
    seed: int = 0,
) -> tuple:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_classes, n_features)) * 3.0
    X_list, t_list = [], []
    for c in range(n_classes):
        X_list.append(centers[c] + rng.normal(size=(n_per_class, n_features)))
        t_list.append(np.full(n_per_class, c))
    X = np.vstack(X_list)
    t = np.concatenate(t_list)

    # シャッフルして train / val に分割 (80 : 20)
    perm = rng.permutation(len(X))
    X, t = X[perm], t[perm]
    val_size = int(len(X) * 0.2)
    return X[val_size:], t[val_size:], X[:val_size], t[:val_size]


# ============================================================
# 2. 学習関数: 1 つの (lr, weight_decay) 設定で訓練し
#    最終 val/train accuracy を返す
# ============================================================
def train_once(
    X_train: np.ndarray,
    t_train: np.ndarray,
    X_val: np.ndarray,
    t_val: np.ndarray,
    lr: float,
    weight_decay: float,
    hidden_sizes: list,
    n_classes: int,
    epochs: int = 30,
    batch_size: int = 32,
) -> tuple:
    he = HeInitializer()

    # hidden_sizes に従って Dense + ReLU を積む。最終層は Dense + Softmax
    layers: list = []
    prev = X_train.shape[1]
    for h in hidden_sizes:
        layers.append(Dense(prev, h, initializer=he))
        layers.append(ReLU())
        prev = h
    layers.append(Dense(prev, n_classes, initializer=he))
    layers.append(Softmax())

    net = Network(
        layers=layers,
        loss=CrossEntropyLoss(),
        optimizer=SGD(lr=lr),
        weight_decay=weight_decay,
    )

    net.fit(X_train, t_train, epochs=epochs, batch_size=batch_size)
    return net.evaluate(X_val, t_val), net.evaluate(X_train, t_train)


# ============================================================
# 3. ランダムサーチ本体
# ============================================================
def random_search(
    X_train: np.ndarray,
    t_train: np.ndarray,
    X_val: np.ndarray,
    t_val: np.ndarray,
    n_trials: int = 30,
    hidden_sizes: list = [100, 100, 100],
    n_classes: int = 10,
    seed: int = 42,
) -> list:
    rng = np.random.default_rng(seed)
    results = []
    for trial in range(n_trials):
        # 対数一様分布から sampling: 10^x  (x は一様乱数)
        # 元コード: weight_decay ∈ [1e-8, 1e-4], lr ∈ [1e-6, 1e-2]
        # 合成データ用に lr 範囲を狭めて [1e-3, 1e-1] へ
        weight_decay = 10 ** rng.uniform(-8, -4)
        lr = 10 ** rng.uniform(-3, -1)

        val_acc, train_acc = train_once(
            X_train, t_train, X_val, t_val,
            lr=lr, weight_decay=weight_decay,
            hidden_sizes=hidden_sizes, n_classes=n_classes,
        )
        results.append({"val_acc": val_acc, "train_acc": train_acc, "lr": lr, "wd": weight_decay})
        print(
            f"trial {trial + 1:3d}/{n_trials} | "
            f"val_acc={val_acc:.3f} train_acc={train_acc:.3f} | "
            f"lr={lr:.4e} wd={weight_decay:.4e}"
        )
    return results


# ============================================================
# 4. main
# ============================================================
def main() -> None:
    np.random.seed(0)
    X_train, t_train, X_val, t_val = build_dataset()
    print(
        f"dataset: train={X_train.shape}, val={X_val.shape}, "
        f"classes=10, features=32"
    )
    print()

    results = random_search(
        X_train, t_train, X_val, t_val,
        n_trials=20,
        hidden_sizes=[100, 100, 100],
    )

    # val_acc で降順ソートして Best-N を表示
    results.sort(key=lambda r: r["val_acc"], reverse=True)
    print()
    print("=========== Best Hyperparameters ===========")
    top_n = min(5, len(results))
    for i, r in enumerate(results[:top_n]):
        print(
            f"Best-{i + 1}  val_acc={r['val_acc']:.3f}  "
            f"train_acc={r['train_acc']:.3f}  "
            f"lr={r['lr']:.4e}  weight_decay={r['wd']:.4e}"
        )


if __name__ == "__main__":
    main()
