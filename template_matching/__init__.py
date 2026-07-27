"""
Template Matching Package
=========================
Standalone zero-shot DINOv3 FPN template matching without YAML configuration dependencies.
"""

from .config import MorphologyConfig, TemplateMatcherConfig
from .matcher import Detection, ReferenceObject, TemplateMatcher

__all__ = [
    "TemplateMatcher",
    "TemplateMatcherConfig",
    "MorphologyConfig",
    "Detection",
    "ReferenceObject",
]
