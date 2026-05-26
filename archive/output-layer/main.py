import numpy as np


# 恒等関数
# 入力をそのまま出力するだけ
def identity_function(x):
    return x


# ソフトマックス関数
# 入力を確率分布に変換して出力
def softmax(x):
    # ステップ1: 数値安定化のため最大値を引く(全要素が0以下になる)
    shifted_x = x - np.max(x)
    
    # ステップ2: 指数関数で全て正の値に変換(差が強調される)
    exp_x = np.exp(shifted_x)
    
    # ステップ3: 合計で割って確率分布にする(合計=1)
    y = exp_x / np.sum(exp_x)
    
    return y
