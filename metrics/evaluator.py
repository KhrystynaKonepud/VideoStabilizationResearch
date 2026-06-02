"""
Main evaluation orchestrator for video stabilization quality metrics.

EvaluationReport — data container for all metric groups.
VideoStabilizationEvaluator — builds reports from trajectory data or video files.

Metric groups are populated as modules are implemented.
Current:  motion_stability  (ITF, variance dx/dy/dθ)
          image_quality     (PSNR, SSIM)
Planned:  geometric         (Cropping Ratio, Distortion Score)
          performance       (Processing Time, FPS)
          method_specific   (Keypoints count, Inlier ratio)

Usage — fast path (trajectory data from ORBStabilizer):
    evaluator = VideoStabilizationEvaluator()
    report = evaluator.evaluate_from_trajectory(
        original_trajectory=stabilizer.trajectory,
        smoothed_trajectory=stabilizer.smoothed_trajectory,
        num_frames=result.num_frames_processed,
        algorithm_name="ORB+Kalman",
        video_name="shaky.avi",
    )
    print(report)
    print(report.to_json())

Usage — slow path (video files only):
    report = evaluator.evaluate_from_videos(
        original_video=Path("input.avi"),
        stabilized_video=Path("output.mp4"),
        algorithm_name="ExternalStabilizer",
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from metrics.motion_stability import MotionStabilityComputer, MotionStabilityMetrics
from metrics.image_quality import ImageQualityComputer, ImageQualityMetrics


# ---------------------------------------------------------------------------
# Report container
# ---------------------------------------------------------------------------

@dataclass
class EvaluationReport:
    """
    Complete evaluation report for one stabilization run.

    Metric groups are Optional — only those computed for the current run
    will be non-None.  to_dict() / to_json() skip None groups automatically.

    Attributes:
        algorithm_name:   Name / identifier of the stabilization algorithm.
        video_name:       Source video filename (used for display only).
        num_frames:       Number of frames in the evaluation window.
        motion_stability: ITF + inter-frame variance (dx, dy, dθ).
    """

    algorithm_name: str
    video_name: str
    num_frames: int

    # ---- metric groups (extend here as new modules are added) ----
    motion_stability: Optional[MotionStabilityMetrics] = field(default=None)
    image_quality:    Optional[ImageQualityMetrics]    = field(default=None)
    # geometric:       Optional[GeometricMetrics]       = field(default=None)
    # performance:     Optional[PerformanceMetrics]     = field(default=None)
    # method_specific: Optional[MethodSpecificMetrics]  = field(default=None)

    # ----------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-safe).  None groups are omitted."""
        d: dict = {
            "algorithm":  self.algorithm_name,
            "video":      self.video_name,
            "num_frames": self.num_frames,
        }
        if self.motion_stability is not None:
            d["motion_stability"] = self.motion_stability.to_dict()
        if self.image_quality is not None:
            d["image_quality"] = self.image_quality.to_dict()
        return d

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def __str__(self) -> str:
        sep = "=" * 55
        header = (
            f"Evaluation Report — {self.algorithm_name}\n"
            f"Video: {self.video_name}  |  Frames: {self.num_frames}\n"
            f"{sep}"
        )
        sections: List[str] = [header]

        if self.motion_stability is not None:
            sections.append(str(self.motion_stability))
        if self.image_quality is not None:
            sections.append(str(self.image_quality))

        if len(sections) == 1:
            sections.append("  (no metrics computed)")

        return "\n".join(sections)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class VideoStabilizationEvaluator:
    """
    Computes all quality metrics for a stabilization run.

    Primary API: evaluate() — single call, accurate, works for any stabilizer.

    Motion stability is always measured from actual output video frames via
    optical flow (not from internal trajectory data), so results are comparable
    across different algorithms regardless of implementation.

    Image quality uses PSNR (cv2) and SSIM (skimage / Wang et al. 2004).
    When a ground-truth stable video is available (e.g. DeepStab dataset),
    metrics are computed against it; otherwise original vs stabilized is used.
    """

    def __init__(self) -> None:
        self._motion        = MotionStabilityComputer()
        self._image_quality = ImageQualityComputer()

    # ----------------------------------------------------------------
    # Primary API
    # ----------------------------------------------------------------

    def evaluate(
        self,
        original_video: Path,
        stabilized_video: Path,
        ground_truth_video: Optional[Path] = None,
        algorithm_name: str = "unknown",
        video_name: str = "",
        crop_ratio: float = 1.0,
    ) -> EvaluationReport:
        """
        Compute all metrics for one stabilization run.

        Motion stability is extracted from the actual output video via optical
        flow — this correctly accounts for crop/resize and is algorithm-agnostic.

        Image quality is computed against ground_truth_video if provided,
        otherwise against the original (measures distortion).

        Args:
            original_video:     Path to the original unstabilised video.
            stabilized_video:   Path to the stabilised output video.
            ground_truth_video: Optional reference stable video (e.g. DeepStab).
            algorithm_name:     Label shown in the report.
            video_name:         Source filename shown in the report.
            crop_ratio:         Crop ratio applied during stabilization (default 1.0 = no crop).
                                Passed to motion stability to remove scale-amplification bias.

        Returns:
            EvaluationReport with motion_stability and image_quality populated.
        """
        original_video   = Path(original_video)
        stabilized_video = Path(stabilized_video)

        name = video_name or original_video.name

        # Motion stability — measured from actual output video
        motion, num_frames = self._motion.compute_from_videos(
            original_video, stabilized_video, crop_ratio=crop_ratio
        )

        # Image quality
        if ground_truth_video is not None:
            iq = self._image_quality.compute_stabilized_vs_ground_truth(
                stabilized_video, Path(ground_truth_video)
            )
        else:
            iq = self._image_quality.compute_original_vs_stabilized(
                original_video, stabilized_video
            )

        return EvaluationReport(
            algorithm_name=algorithm_name,
            video_name=name,
            num_frames=num_frames,
            motion_stability=motion,
            image_quality=iq,
        )
