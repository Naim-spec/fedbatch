"""A digital twin of a fed-batch fermentation: simulate, identify, optimise."""

from . import feeding
from .estimate import bootstrap, fit, synthetic_dataset
from .model import Conditions, Parameters, final_product, growth_rate, simulate

__version__ = "1.0.0"
__all__ = [
    "Parameters", "Conditions", "simulate", "growth_rate", "final_product",
    "feeding", "synthetic_dataset", "fit", "bootstrap",
]
