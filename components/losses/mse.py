"""
MSE (平均二乗誤差) 損失
- forward(y, t) -> 0.5 * sum((y - t)^2)
- backward() -> (y - t)
"""

from typing import Optional

import numpy as np


class MSELoss:
    def __init__(self) -> None:
        self.y: Optional[np.ndarray] = None
        self.t: Optional[np.ndarray] = None

    def forward(self, y: np.ndarray, t: np.ndarray) -> float:
        self.y = y
        self.t = t
        return float(0.5 * np.sum((y - t) ** 2))

    def backward(self) -> np.ndarray:
        assert self.y is not None and self.t is not None, "forward を先に呼ぶ必要がある"
        return self.y - self.t
