"""
components.losses: CrossEntropyLoss / MSELoss の re-export
"""

from .cross_entropy import CrossEntropyLoss
from .mse import MSELoss

__all__ = ["CrossEntropyLoss", "MSELoss"]
