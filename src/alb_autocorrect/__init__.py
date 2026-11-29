"""alb_autocorrect - offline Albanian autocorrect.

Public API:
    correct(text: str) -> str      correct a string
    Config                         runtime configuration
"""

from .config import Config
from .corrector import correct

__all__ = ["correct", "Config"]
__version__ = "0.5.0"
