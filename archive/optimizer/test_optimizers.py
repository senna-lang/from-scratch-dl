"""
optimizer パッケージの単体テスト

実行:
    cd optimizer
    python -m unittest test_optimizers.py
"""

import unittest

import numpy as np

from sgd import SGD
from momentum import Momentum, Nesterov
from adagrad import AdaGrad
from rmsprop import RMSProp
from adam import Adam


def _make_params_and_grads():
    """テスト用の params と grads を作る (in-place 更新の動作確認に使う)"""
    params = {
        "W": np.array([1.0, 2.0, 3.0]),
        "b": np.array([0.5, -0.5]),
    }
    grads = {
        "W": np.array([0.1, 0.2, 0.3]),
        "b": np.array([0.01, -0.01]),
    }
    return params, grads


# ------------------------------------------------------------
# SGD
# ------------------------------------------------------------
class TestSGD(unittest.TestCase):
    def test_update_formula(self):
        """W ← W - lr * dL/dW が正しく適用されること"""
        params, grads = _make_params_and_grads()
        SGD(lr=0.1).update(params, grads)

        np.testing.assert_allclose(params["W"], [1.0 - 0.01, 2.0 - 0.02, 3.0 - 0.03])
        np.testing.assert_allclose(params["b"], [0.5 - 0.001, -0.5 + 0.001])


# ------------------------------------------------------------
# Momentum / Nesterov
# ------------------------------------------------------------
class TestMomentum(unittest.TestCase):
    def test_first_step_equals_sgd(self):
        """v が 0 で初期化されるので、1 ステップ目は SGD と同じ更新量"""
        params_m, grads = _make_params_and_grads()
        params_s, _ = _make_params_and_grads()

        Momentum(lr=0.1, momentum=0.9).update(params_m, grads)
        SGD(lr=0.1).update(params_s, grads)

        np.testing.assert_allclose(params_m["W"], params_s["W"])

    def test_velocity_accumulates(self):
        """2 ステップ目は速度が効いて SGD より大きく動くこと"""
        params, grads = _make_params_and_grads()
        opt = Momentum(lr=0.1, momentum=0.9)
        opt.update(params, grads)
        before = params["W"].copy()
        opt.update(params, grads)

        # 2 ステップ目の動き量 (絶対値) が 1 ステップ目より大きい
        delta1 = np.abs(before - np.array([1.0, 2.0, 3.0]))
        delta2 = np.abs(params["W"] - before)
        self.assertTrue(np.all(delta2 > delta1))


class TestNesterov(unittest.TestCase):
    def test_runs_without_error(self):
        """Nesterov が一通り動くこと (形状崩れず NaN を出さない)"""
        params, grads = _make_params_and_grads()
        opt = Nesterov(lr=0.1, momentum=0.9)
        for _ in range(5):
            opt.update(params, grads)
        for v in params.values():
            self.assertFalse(np.any(np.isnan(v)))


# ------------------------------------------------------------
# AdaGrad / RMSProp
# ------------------------------------------------------------
class TestAdaGrad(unittest.TestCase):
    def test_h_monotonically_increases(self):
        """h は二乗和なので単調非減少であること"""
        params, grads = _make_params_and_grads()
        opt = AdaGrad(lr=0.1)
        opt.update(params, grads)
        h1 = opt.h["W"].copy()  # type: ignore[index]
        opt.update(params, grads)
        h2 = opt.h["W"]          # type: ignore[index]
        self.assertTrue(np.all(h2 >= h1))


class TestRMSProp(unittest.TestCase):
    def test_h_bounded_by_decay(self):
        """指数移動平均なので、勾配が一定なら h は (g^2) に収束していくこと"""
        params = {"W": np.zeros(3)}
        grads = {"W": np.ones(3)}  # 常に勾配 1
        opt = RMSProp(lr=0.0, decay_rate=0.9)  # lr=0 にして params は動かさず h だけ観察

        for _ in range(1000):
            opt.update(params, grads)

        # g=1 なので h は 1 に収束するはず
        np.testing.assert_allclose(opt.h["W"], np.ones(3), atol=1e-3)  # type: ignore[index]


# ------------------------------------------------------------
# Adam
# ------------------------------------------------------------
class TestAdam(unittest.TestCase):
    def test_iter_counter_increments(self):
        params, grads = _make_params_and_grads()
        opt = Adam()
        opt.update(params, grads)
        opt.update(params, grads)
        self.assertEqual(opt.iter, 2)

    def test_minimizes_quadratic(self):
        """簡単な二次関数 f(W) = sum(W^2) を Adam で最小化できること"""
        params = {"W": np.array([5.0, -3.0, 2.0])}
        opt = Adam(lr=0.1)

        for _ in range(500):
            grads = {"W": 2 * params["W"]}  # df/dW = 2W
            opt.update(params, grads)

        # 原点に十分近づいたか
        np.testing.assert_allclose(params["W"], np.zeros(3), atol=1e-2)


# ------------------------------------------------------------
# 共通インターフェース
# ------------------------------------------------------------
class TestCommonInterface(unittest.TestCase):
    """全 optimizer が同じ呼び出し方で使えること"""

    def test_all_optimizers_share_update_signature(self):
        params, grads = _make_params_and_grads()
        optimizers = [
            SGD(),
            Momentum(),
            Nesterov(),
            AdaGrad(),
            RMSProp(),
            Adam(),
        ]
        for opt in optimizers:
            p = {k: v.copy() for k, v in params.items()}
            opt.update(p, grads)  # 例外なく動けば OK
            for v in p.values():
                self.assertFalse(np.any(np.isnan(v)))


if __name__ == "__main__":
    unittest.main()
