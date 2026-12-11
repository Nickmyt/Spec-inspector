"""Spec-inspector: check a computer's hardware and recommend local AI models."""

from .detect import GPU, SystemSpecs, detect

__all__ = ["GPU", "SystemSpecs", "detect"]
__version__ = "0.1.0"
