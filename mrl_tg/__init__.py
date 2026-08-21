"""MRL-TextGrad runtime-learning package."""

from mrl_tg.__version__ import __version__, __author__, __description__
from .controller import VPIController
from .critic import RegionalTextGradCritic
from .router import FixedRegionRouter
from .textgrad_engine import ProviderTextGradEngine

__all__ = [
    "FixedRegionRouter",
    "ProviderTextGradEngine",
    "RegionalTextGradCritic",
    "VPIController",
    "__version__",
    "__author__",
    "__description__",
]
