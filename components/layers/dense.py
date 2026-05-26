"""
Dense (全結合) レイヤ
- forward(x) -> x @ W + b
- backward(dy) -> dx を返し、self.grads['W'], self.grads['b'] を更新する
- params: {'W', 'b'}, grads: {'W', 'b'} を公開し optimizer から参照する
- initializer は callable(shape) -> ndarray であれば任意の手法を差し替え可能
"""

from typing import Callable, Dict, Optional

import numpy as np


def _default_initializer(shape: tuple) -> np.ndarray:
    # ナイーブな小スケール初期化 (動作確認用)
    # 推奨は HeInitializer / XavierInitializer の差し替え
    return 0.01 * np.random.randn(*shape)


class Dense:
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        initializer: Optional[Callable[[tuple], np.ndarray]] = None,
    ) -> None:
        # initializer を差し替えできるようにする。指定が無ければデフォルトの
        # 小スケールガウス初期化を使う
        init = initializer if initializer is not None else _default_initializer
        self.params: Dict[str, np.ndarray] = {
            "W": init((in_dim, out_dim)),
            "b": np.zeros(out_dim),
        }
        self.grads: Dict[str, np.ndarray] = {
            "W": np.zeros_like(self.params["W"]),
            "b": np.zeros_like(self.params["b"]),
        }
        # backward で W^T と x が必要なので forward 入力を保存する
        self.x: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        # dy: 上流から流れてくる「出力 y に対する loss の勾配」 (B, out_dim)
        #     = ∂L/∂y  (B はバッチサイズ, out_dim は出力次元)
        # この関数の責務:
        #   1. dx (= ∂L/∂x) を返す                → 1 つ前の layer に勾配を流す
        #   2. self.grads["W"] (= ∂L/∂W) を書く  → optimizer が読んで W を更新する
        #   3. self.grads["b"] (= ∂L/∂b) を書く  → optimizer が読んで b を更新する
        # いずれも y = x @ W + b を W, b, x で偏微分した連鎖律から導出される。

        assert self.x is not None, "forward を先に呼ぶ必要がある"

        # --- 1. 入力に対する勾配 dx (return 値、上流の layer に流す) ---
        # 連鎖律: ∂L/∂x_ij = Σ_k (∂L/∂y_ik · ∂y_ik/∂x_ij) = Σ_k dy_ik · W_jk
        # これは行列で書くと dy @ W.T
        # 形: (B, out_dim) @ (out_dim, in_dim) → (B, in_dim)
        dx = dy @ self.params["W"].T

        # --- 2. W に対する勾配 (self.grads["W"] に保存) ---
        # 連鎖律: ∂L/∂W_jk = Σ_i (∂L/∂y_ik · ∂y_ik/∂W_jk) = Σ_i x_ij · dy_ik
        # これは行列で書くと x.T @ dy (バッチ軸 B の和が内積で自然に取られる)
        # 形: (in_dim, B) @ (B, out_dim) → (in_dim, out_dim)  = W と同形
        # 直感: 「入力 x と出力勾配 dy の "外積" を全サンプル分足し合わせる」
        self.grads["W"] = self.x.T @ dy

        # --- 3. b に対する勾配 (self.grads["b"] に保存) ---
        # y_ik = ... + b_k より ∂y_ik/∂b_k = 1 なので、∂L/∂b_k = Σ_i dy_ik
        # → dy をバッチ軸 (axis=0) で合計するだけ
        # 形: (B, out_dim) → (out_dim,)  = b と同形
        self.grads["b"] = np.sum(dy, axis=0)

        # dx だけが戻り値。grads は side effect として self に書き込み済み。
        return dx
