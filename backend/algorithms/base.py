"""
Abstract base classes for video stabilization algorithms.

This module defines the interface that all stabilization algorithms must implement,
ensuring consistency across different approaches (ORB, SIFT, SURF, Deep Learning, etc.).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import numpy as np
from pathlib import Path


@dataclass
class StabilizationConfig:
    """
    Base configuration for all stabilization algorithms.

    Attributes:
        output_path: Optional path for saving stabilized video
        save_visualization: Whether to save visualization plots
        crop_ratio: Fraction of frame to keep after cropping (0-1)
        fps: Frames per second for output video (None = use source fps)
        codec: Video codec for output (mp4v, xvid, etc.)
    """
    output_path: Optional[Path] = None
    save_visualization: bool = False
    crop_ratio: float = 0.9
    fps: Optional[int] = None
    codec: str = 'avc1'

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.

        Returns:
            Dictionary representation of configuration
        """
        return {k: (str(v) if isinstance(v, Path) else v)
                for k, v in self.__dict__.items()}


@dataclass
class StabilizationResult:
    """
    Results from video stabilization process.

    Attributes:
        success: Whether stabilization completed successfully
        output_path: Path to stabilized video file
        num_frames_processed: Number of frames successfully processed
        num_frames_failed: Number of frames that failed processing
        avg_features_detected: Average number of features detected per frame
        avg_matches: Average number of feature matches per frame
        processing_time: Total processing time in seconds
        trajectory_smoothness: Metric for trajectory smoothness (0-1)
        error_log: List of error messages encountered
    """
    success: bool
    output_path: Optional[Path]
    num_frames_processed: int
    num_frames_failed: int
    avg_features_detected: float
    avg_matches: float
    processing_time: float
    avg_inlier_ratio: Optional[float] = None
    distortion_score: Optional[float] = None
    trajectory_smoothness: Optional[float] = None
    error_log: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        """String representation of results."""
        status = "SUCCESS" if self.success else "FAILED"
        return (
            f"Stabilization {status}\n"
            f"  Output: {self.output_path}\n"
            f"  Frames processed: {self.num_frames_processed}\n"
            f"  Frames failed: {self.num_frames_failed}\n"
            f"  Avg features: {self.avg_features_detected:.1f}\n"
            f"  Avg matches: {self.avg_matches:.1f}\n"
            + (f"  Avg inlier ratio: {self.avg_inlier_ratio:.1%}\n" if self.avg_inlier_ratio is not None else "")
            + f"  Processing time: {self.processing_time:.2f}s\n"
            f"  Trajectory smoothness: {self.trajectory_smoothness:.3f if self.trajectory_smoothness else 'N/A'}"
        )


class VideoStabilizer(ABC):
    """
    Abstract base class for all video stabilization algorithms.

    This class defines the interface that all stabilization algorithms must implement,
    ensuring consistency across different approaches (ORB, SIFT, SURF, Deep Learning, etc.).

    All subclasses must implement:
        - _validate_config(): Validate algorithm-specific configuration
        - stabilize_video(): Stabilize a complete video file
        - stabilize_frame(): Stabilize a single frame
        - reset(): Reset internal state
    """

    def __init__(self, config: StabilizationConfig):
        """
        Initialize the stabilizer.

        Args:
            config: Configuration object specific to the algorithm
        """
        self.config = config
        self._validate_config()

    @abstractmethod
    def _validate_config(self) -> None:
        """
        Validate configuration parameters.

        Raises:
            ConfigurationError: If configuration parameters are invalid
        """
        pass

    @abstractmethod
    def stabilize_video(
        self,
        input_path: Path,
        output_path: Optional[Path] = None
    ) -> StabilizationResult:
        """
        Stabilize a video file.

        Args:
            input_path: Path to input unstable video file
            output_path: Optional path for saving stabilized video

        Returns:
            StabilizationResult containing metrics and status

        Raises:
            VideoReadError: If input video cannot be read
            VideoWriteError: If output video cannot be written
        """
        pass

    @abstractmethod
    def stabilize_frame(
        self,
        frame: np.ndarray,
        prev_frame: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Stabilize a single frame (for real-time processing).

        Args:
            frame: Current frame as numpy array (H, W, 3)
            prev_frame: Previous frame for motion estimation

        Returns:
            Stabilized frame as numpy array

        Raises:
            InsufficientFeaturesError: If insufficient features detected
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """
        Reset internal state (trajectory, buffers, etc.).

        This method should clear all accumulated state to allow
        processing a new video with the same stabilizer instance.
        """
        pass

    @staticmethod
    def _compute_distortion_score(transforms) -> float:
        """
        Compute mean geometric distortion across all frame transforms.

        For each transform matrix, decompose the 2x2 rotation+scale part via SVD.
        Singular values of a pure rigid transform are both 1.
        Deviation from [1, 1] → scale change or shear → distortion.

        Args:
            transforms: List of TransformationData objects with .matrix and .num_matches

        Returns:
            Mean distortion score (0 = no distortion, higher = more distortion)
        """
        scores = []
        for t in transforms:
            if t.num_matches == 0:
                continue
            M = t.matrix
            R = M[:2, :2]
            try:
                _, s, _ = np.linalg.svd(R)
                scale_deviation = abs(s[0] - 1.0) + abs(s[1] - 1.0)
                anisotropy = abs(s[0] - s[1])
                perspective = float(np.linalg.norm(M[2, :2])) if M.shape == (3, 3) else 0.0
                scores.append(scale_deviation + anisotropy + perspective)
            except np.linalg.LinAlgError:
                continue
        return float(np.mean(scores)) if scores else 0.0

    def get_info(self) -> Dict[str, Any]:
        """
        Get algorithm information and configuration.

        Returns:
            Dictionary with algorithm name and configuration
        """
        return {
            'name': self.__class__.__name__,
            'config': self.config.to_dict()
        }
