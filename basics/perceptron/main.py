import numpy as np

# def AND(x1, x2):
#     # define weights and threshold
#     w1, w2, theta = 0.5, 0.5, 0.7
#     tmp = x1 * w1 + x2 * w2
#     if tmp <= theta:
#         return 0
#     else:
#         return 1


def AND(x1, x2):
    x = np.array([x1, x2])
    # 入力信号の重要度
    w = np.array([0.5, 0.5])
    # bias
    # 発火のしやすさをコントロール
    b = -0.7
    tmp = np.sum(x * w) + b
    # この判定部分が活性化関数
    if tmp <= 0:
        return 0
    else:
        return 1


def NAND(x1, x2):
    x = np.array([x1, x2])
    # 重みとバイアスは負に
    w = np.array([-0.5, -0.5])
    b = 0.7
    tmp = np.sum(x * w) + b
    if tmp <= 0:
        return 0
    else:
        return 1


# 構造はANDと同じ
# 重みとバイアスがANDと異なる
def OR(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5])
    b = -0.2
    tmp = np.sum(x * w) + b
    if tmp <= 0:
        return 0
    else:
        return 1


# 排他的論理和は単層パーセプトロンで表現できない（非線形を表現できない）
# 2層パーセプトロンで表現する必要がある
# 多層パーセプトロンと言う
def XOR(x1, x2):
    s1 = NAND(x1, x2)
    s2 = OR(x1, x2)
    y = AND(s1, s2)
    return y
