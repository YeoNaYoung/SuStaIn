"""Config-driven z-score SuStaIn (Young et al., Nat Commun 2018;9:4273).

Importing this package does not import pySuStaIn. The fitting functions do, when called.
"""
from .config import Config, load_config
from .data import build_input

__all__ = ["Config", "load_config", "build_input"]
