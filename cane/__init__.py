"""
CANE - Constraint Attribution & Null Evaluation

A software artifact for running constraint ablations and null hierarchy
analysis to determine which constraints drive which structural effects,
and which effects survive null controls.

This is a constraint experiment. It is NOT a physics model.
"""

__version__ = "1.0.2"
__author__ = "CANE Contributors"

from .config import CANEConfig
from .core.runner import CANERunner

__all__ = ["CANEConfig", "CANERunner", "__version__"]
