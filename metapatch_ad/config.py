"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for model parameters."""
    pass


@dataclass
class DriftSimConfig:
    """Configuration for drift simulation parameters."""
    pass


@dataclass
class DetectionConfig:
    """Configuration for drift detection parameters."""
    pass


@dataclass
class Config:
    """Main configuration class."""
    model: Optional[ModelConfig] = None
    drift_sim: Optional[DriftSimConfig] = None
    detection: Optional[DetectionConfig] = None
