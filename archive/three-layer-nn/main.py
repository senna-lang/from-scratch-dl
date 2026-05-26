import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


X = np.array([1.0, 0.5])

# ----------- １層目 ------------
W1 = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
B1 = np.array([0.1, 0.2, 0.3])

# 1層目のニューロンへの信号
A1 = np.dot(X, W1) + B1

Z1 = sigmoid(A1)
# ↓ 2層目への入力

# ----------- ２層目 ------------
W2 = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
B2 = np.array([0.1, 0.2])

# 2層目のニューロンへの信号
A2 = np.dot(Z1, W2) + B2

Z2 = sigmoid(A2)


# ----------- 出力層 ------------
# 出力層の活性化関数
# 恒等関数
# NOTE: 出力層の活性化関数は、回帰問題では恒等関数、２クラス分類ではシグモイド関数、多クラス分類ではソフトマックス関数を使用する。
def identity_function(x):
    return x


W3 = np.array([[0.1, 0.3], [0.2, 0.4]])
B3 = np.array([0.1, 0.2])

# 出力層のニューロンへの信号
A3 = np.dot(Z2, W3) + B3

Y = identity_function(A3)
