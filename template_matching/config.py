"""
Template Matcher Configuration
==============================
Defines the parameters for multi-scale FPN template matching, reference augmentation,
confidence thresholds, and morphological post-processing using Python dataclasses.
No YAML files or parsers required.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class MorphologyConfig:
    """Configuration for morphological operations during bounding box extraction."""
    kernel_shape: str = "ellipse"  # Options: "ellipse", "rect", "cross"
    kernel_size: int = 9           # Kernel size for morphological closing


@dataclass
class TemplateMatcherConfig:
    """Configuration for zero-shot DINO FPN template matching."""
    # FPN settings
    fpn_levels: Dict[str, int] = field(default_factory=lambda: {"P3": 224, "P4": 168, "P5": 112})
    fusion_method: str = "max"     # Options: "max", "mean", "weighted"
    fusion_weights: List[float] = field(default_factory=lambda: [0.5, 0.3, 0.2])
    upsample_order: int = 1        # Interpolation order (1 = bilinear, 3 = bicubic)

    # Reference registration settings
    augment: bool = False          # Enable horizontal/vertical flips and scale jittering
    augment_scales: List[float] = field(default_factory=lambda: [0.9, 1.1])

    # Matching & detection thresholds
    cls_threshold: float = 0.3
    min_confidence: float = 0.25   # Minimum absolute similarity to trigger a valid detection
    threshold_ratio: float = 0.60  # Slices the heatmap at 60% of the peak to define the box
    noise_floor: float = 0.15      # Absolute minimum threshold floor
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    nms_iou_threshold: float = 0.5 # Non-Maximum Suppression overlap threshold
