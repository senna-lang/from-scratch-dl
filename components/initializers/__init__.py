"""
components.initializers: HeInitializer / XavierInitializer の re-export
"""

from .he import HeInitializer
from .xavier import XavierInitializer

__all__ = ["HeInitializer", "XavierInitializer"]
