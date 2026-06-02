"""
Image quality metrics: PSNR and SSIM.

Both metrics are computed frame-by-frame then aggregated (mean, min, std).

PSNR  — cv2.PSNR(), measures pixel-level fidelity.  Higher = better (dB).
SSIM  — Wang et al. (2004) implemented with OpenCV primitives on grayscale.
        Measures perceptual similarity (luminance, contrast, structure).
        Range [0, 1]. Higher = better.

Two comparison modes
--------------------
- original_vs_stabilized   : measures distortion introduced by the stabilizer.
  High PSNR/SSIM = frame content was well-preserved.
  Note: some drop is expected because cropping/warping shifts pixels.

- stabilized_vs_ground_truth : gold-standard evaluation.
  Used when a reference stable video is available (e.g. DeepStab dataset).
  High PSNR/SSIM = output is close to the ideal stable reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class ImageQualityMetrics:
    """
    Per-video image quality evaluation results.

    Attributes:
        psnr_mean:  Average PSNR across all compared frames (dB).
                    Typical range: 20-50 dB.  < 25 poor, > 40 excellent.
        psnr_min:   Worst-frame PSNR — flags problematic frames.
        psnr_std:   Frame-to-frame PSNR spread (consistency indicator).

        ssim_mean:  Average SSIM.  0-1.  > 0.9 high quality.
        ssim_min:   Worst-frame SSIM.
        ssim_std:   Frame-to-frame SSIM spread.

        num_frames_compared: Number of frame pairs evaluated.
        comparison_mode:     'original_vs_stabilized' or
                             'stabilized_vs_ground_truth'.
    """

    psnr_mean: float
    psnr_min:  float
    psnr_std:  float

    ssim_mean: float
    ssim_min:  float
    ssim_std:  float

    num_frames_compared: int
    comparison_mode: str

    def to_dict(self) -> dict:
        return {
            "psnr_mean":           round(float(self.psnr_mean), 2),
            "psnr_min":            round(float(self.psnr_min),  2),
            "psnr_std":            round(float(self.psnr_std),  2),
            "ssim_mean":           round(float(self.ssim_mean), 4),
            "ssim_min":            round(float(self.ssim_min),  4),
            "ssim_std":            round(float(self.ssim_std),  4),
            "num_frames_compared": self.num_frames_compared,
            "comparison_mode":     self.comparison_mode,
        }

    def __str__(self) -> str:
        return (
            "=== Image Quality ===\n"
            f"  PSNR: mean={self.psnr_mean:.2f} dB  "
            f"min={self.psnr_min:.2f} dB  std={self.psnr_std:.2f}\n"
            f"  SSIM: mean={self.ssim_mean:.4f}     "
            f"min={self.ssim_min:.4f}     std={self.ssim_std:.4f}\n"
            f"  Frames: {self.num_frames_compared}  ({self.comparison_mode})"
        )


# ---------------------------------------------------------------------------
# Computer class
# ---------------------------------------------------------------------------

class ImageQualityComputer:
    """
    Computes PSNR and SSIM between two videos frame by frame.

    PSNR uses cv2.PSNR() (built-in, all 3 BGR channels).
    SSIM uses skimage.metrics.structural_similarity — reference implementation
    of Wang et al. (2004) on grayscale with Gaussian weights (sigma=1.5, win=11).
    """

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def compute_original_vs_stabilized(
        self,
        original_path: Path,
        stabilized_path: Path,
    ) -> ImageQualityMetrics:
        """
        Compare original and stabilized video frame by frame.

        Measures how much content was altered by the stabilizer.
        Some drop in PSNR/SSIM is expected (cropping shifts pixels).

        Args:
            original_path:   Path to the original unstabilized video.
            stabilized_path: Path to the stabilized output video.

        Returns:
            ImageQualityMetrics with mode 'original_vs_stabilized'.
        """
        psnr, ssim = self._compare_videos(Path(original_path), Path(stabilized_path))
        return self._build(psnr, ssim, "original_vs_stabilized")

    def compute_stabilized_vs_ground_truth(
        self,
        stabilized_path: Path,
        ground_truth_path: Path,
    ) -> ImageQualityMetrics:
        """
        Compare stabilized video against a ground-truth stable reference.

        Gold-standard evaluation (requires reference, e.g. DeepStab dataset).
        High PSNR/SSIM means the output closely matches the ideal stable video.

        Args:
            stabilized_path:   Path to the stabilized output video.
            ground_truth_path: Path to the reference stable video.

        Returns:
            ImageQualityMetrics with mode 'stabilized_vs_ground_truth'.
        """
        psnr, ssim = self._compare_videos(Path(stabilized_path), Path(ground_truth_path))
        return self._build(psnr, ssim, "stabilized_vs_ground_truth")

    # ----------------------------------------------------------------
    # Private helpers
    # ----------------------------------------------------------------

    def _compare_videos(
        self,
        path_a: Path,
        path_b: Path,
    ) -> Tuple[List[float], List[float]]:
        """
        Open two videos and compute per-frame PSNR and SSIM.

        Processes min(N_a, N_b) frames. If frame dimensions differ,
        video B frames are resized to match video A.

        Returns:
            (psnr_values, ssim_values) — one float per compared frame pair.

        Raises:
            IOError: If either video file cannot be opened.
        """
        cap_a = cv2.VideoCapture(str(path_a))
        cap_b = cv2.VideoCapture(str(path_b))

        if not cap_a.isOpened():
            raise IOError(f"Cannot open video: {path_a}")
        if not cap_b.isOpened():
            cap_a.release()
            raise IOError(f"Cannot open video: {path_b}")

        psnr_vals: List[float] = []
        ssim_vals: List[float] = []

        try:
            while True:
                ret_a, frame_a = cap_a.read()
                ret_b, frame_b = cap_b.read()

                if not ret_a or not ret_b:
                    break

                # Align dimensions if needed (stabilizer may crop/resize)
                if frame_a.shape != frame_b.shape:
                    h, w = frame_a.shape[:2]
                    frame_b = cv2.resize(frame_b, (w, h), interpolation=cv2.INTER_LINEAR)

                psnr_vals.append(float(cv2.PSNR(frame_a, frame_b)))
                ssim_vals.append(self._ssim(frame_a, frame_b))
        finally:
            cap_a.release()
            cap_b.release()

        return psnr_vals, ssim_vals

    def _ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Compute SSIM between two BGR uint8 frames using skimage reference
        implementation (Wang et al. 2004): Gaussian window 11×11, sigma=1.5.

        Args:
            img1, img2: BGR frames, same size, dtype uint8.

        Returns:
            Mean SSIM over the frame, range [0, 1].
        """
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        return float(structural_similarity(
            gray1, gray2,
            data_range=255,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        ))

    @staticmethod
    def _build(
        psnr: List[float],
        ssim: List[float],
        mode: str,
    ) -> ImageQualityMetrics:
        if not psnr:
            raise ValueError("No frames were compared — verify video paths and lengths.")

        p = np.array(psnr, dtype=np.float64)
        s = np.array(ssim, dtype=np.float64)

        return ImageQualityMetrics(
            psnr_mean=float(np.mean(p)),
            psnr_min=float(np.min(p)),
            psnr_std=float(np.std(p)),
            ssim_mean=float(np.mean(s)),
            ssim_min=float(np.min(s)),
            ssim_std=float(np.std(s)),
            num_frames_compared=len(psnr),
            comparison_mode=mode,
        )
