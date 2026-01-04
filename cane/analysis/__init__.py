"""
CANE Analysis Module

Provides metrics computation, effect size analysis, attribution, and plotting.
"""

from .metrics import MetricComputer
from .effects import EffectAnalyzer
from .attribution import AttributionAnalyzer
from .plots import PlotGenerator

__all__ = ["MetricComputer", "EffectAnalyzer", "AttributionAnalyzer", "PlotGenerator"]
