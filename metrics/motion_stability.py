"""
Motion stability metrics for video stabilization evaluation.

Metrics
-------
- Variance of inter-frame dx, dy, dθ — measured separately for original and
  stabilized trajectories.  Lower variance = smoother motion = less jitter.
- ITF (Inter-frame Transformation Fidelity) — ratio of translational jitter
  (std-based) in the stabilized video vs the original.  ITF < 1 means jitter
  was reduced.  Uses std (not RMS) so intentional camera motion (pans, tilts)
  does not inflate the score.

Two computation paths
---------------------
- compute_from_trajectories(): fast — uses trajectory arrays already produced
  by the stabilizer (no video I/O).
- compute_from_videos(): slow — extracts inter-frame motion from video files
  via sparse Lucas-Kanade optical flow + RANSAC partial-affine estimation.
  Use this when comparing third-party stabilizers that don't expose trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class MotionStabilityMetrics:
    """
    Motion stability evaluation results.

    Variance fields are computed over inter-frame motion differences.
    Units: dx/dy in px², dθ in deg².

    ITF definition used here
    ------------------------
    ITF = std_translation(stabilized) / std_translation(original)

    where std_translation(seq) = sqrt( var(dx) + var(dy) ).

    Using variance (not RMS) isolates pure jitter from intentional camera
    motion (pans, tilts).  A panning shot has a large mean displacement but
    low variance — ITF correctly stays low even when the camera is moving.

    Interpretation:
      ITF < 1  — stabilization reduced translational jitter  (good)
      ITF = 0  — perfect stabilization (no residual jitter)
      ITF > 1  — stabilization introduced more jitter        (bad)
    """

    # Inter-frame motion variance — original video
    var_dx_original: float   # px²
    var_dy_original: float   # px²
    var_da_original: float   # deg²

    # Inter-frame motion variance — stabilized video
    var_dx_stabilized: float
    var_dy_stabilized: float
    var_da_stabilized: float

    # ITF
    itf: float

    # Per-axis variance reduction:  1 - (stab_var / orig_var), clipped to [0, 1]
    # Higher = better stabilization on that axis.
    var_reduction_dx: float
    var_reduction_dy: float
    var_reduction_da: float

    def to_dict(self) -> dict:
        return {
            "itf":                  round(float(self.itf), 4),
            "var_dx_original":      round(float(self.var_dx_original), 4),
            "var_dy_original":      round(float(self.var_dy_original), 4),
            "var_da_original":      round(float(self.var_da_original), 6),
            "var_dx_stabilized":    round(float(self.var_dx_stabilized), 4),
            "var_dy_stabilized":    round(float(self.var_dy_stabilized), 4),
            "var_da_stabilized":    round(float(self.var_da_stabilized), 6),
            "var_reduction_dx":     round(float(self.var_reduction_dx), 4),
            "var_reduction_dy":     round(float(self.var_reduction_dy), 4),
            "var_reduction_da":     round(float(self.var_reduction_da), 4),
        }

    def __str__(self) -> str:
        return (
            "=== Motion Stability ===\n"
            f"  ITF:          {self.itf:.4f}  (lower = better)\n"
            f"  Variance dx:  orig={self.var_dx_original:8.2f} px2  "
            f"stab={self.var_dx_stabilized:8.2f} px2  "
            f"reduction={self.var_reduction_dx:.1%}\n"
            f"  Variance dy:  orig={self.var_dy_original:8.2f} px2  "
            f"stab={self.var_dy_stabilized:8.2f} px2  "
            f"reduction={self.var_reduction_dy:.1%}\n"
            f"  Variance da:  orig={self.var_da_original:8.4f} deg2  "
            f"stab={self.var_da_stabilized:8.4f} deg2  "
            f"reduction={self.var_reduction_da:.1%}"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _var_reduction(orig: float, stab: float) -> float:
    """1 - stab/orig, clipped to [0, 1].  Returns 0 if orig is near zero."""
    if orig < 1e-12:
        return 0.0
    return float(np.clip(1.0 - stab / orig, 0.0, 1.0))


def _std_translation(diffs: np.ndarray) -> float:
    """
    Translational jitter magnitude (std-based, ignores intentional motion).

    Args:
        diffs: Array of shape (N, 3) — columns are [dx, dy, da].

    Returns:
        sqrt( var(dx) + var(dy) )

    Using variance instead of mean² isolates random jitter from deliberate
    camera motion (pans/tilts), which would otherwise inflate the ITF score.
    """
    if len(diffs) == 0:
        return 0.0
    return float(np.sqrt(np.var(diffs[:, 0]) + np.var(diffs[:, 1])))


# ---------------------------------------------------------------------------
# Computer class
# ---------------------------------------------------------------------------

class MotionStabilityComputer:
    """
    Computes ITF and inter-frame variance metrics.

    Sparse optical-flow parameters used in compute_from_videos().
    They are class-level constants so they can be overridden in subclasses
    or tests without touching the method signatures.
    """

    _FEATURE_PARAMS = dict(
        maxCorners=200,
        qualityLevel=0.03,
        minDistance=10,
        blockSize=3,
    )
    _LK_PARAMS = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def compute_from_trajectories(
        self,
        original_trajectory: List[np.ndarray],
        smoothed_trajectory: List[np.ndarray],
    ) -> MotionStabilityMetrics:
        """
        Compute metrics from trajectory arrays (fast path).

        The trajectory arrays are cumulative camera-path vectors of shape (3,):
        [dx_cumulative, dy_cumulative, angle_deg_cumulative].
        Taking np.diff recovers the per-frame inter-frame motions.

        Args:
            original_trajectory:  ORBStabilizer.trajectory  — cumulative path of
                                  the original (unstabilized) camera.
            smoothed_trajectory:  ORBStabilizer.smoothed_trajectory — the target
                                  smooth path; this IS the camera path of the
                                  stabilized output video.

        Returns:
            MotionStabilityMetrics

        Raises:
            ValueError: If either trajectory has fewer than 2 entries.
        """
        if len(original_trajectory) < 2 or len(smoothed_trajectory) < 2:
            raise ValueError(
                f"Trajectories too short to compute metrics: "
                f"original={len(original_trajectory)}, "
                f"smoothed={len(smoothed_trajectory)}"
            )

        orig = np.asarray(original_trajectory, dtype=np.float64)   # (N, 3)
        stab = np.asarray(smoothed_trajectory, dtype=np.float64)   # (N, 3)

        # Inter-frame motion = first difference of cumulative path
        orig_diffs = np.diff(orig, axis=0)   # (N-1, 3)
        stab_diffs = np.diff(stab, axis=0)

        return self._build_metrics(orig_diffs, stab_diffs)

    def compute_from_videos(
        self,
        original_path: Path,
        stabilized_path: Path,
        crop_ratio: float = 1.0,
    ) -> Tuple[MotionStabilityMetrics, int]:
        """
        Compute metrics by extracting inter-frame motion from video files (slow path).

        Motion is extracted with goodFeaturesToTrack → calcOpticalFlowPyrLK →
        estimateAffinePartial2D (RANSAC).  Falls back to zero motion for frames
        where estimation fails.

        Args:
            original_path:   Path to the original unstable video.
            stabilized_path: Path to the stabilized video.
            crop_ratio:      Crop ratio applied during stabilization (0 < crop_ratio <= 1).
                             The stabilized video is upscaled by 1/crop_ratio after cropping,
                             which amplifies residual motion by the same factor.  Dividing
                             measured translations by (1/crop_ratio) = multiplying by
                             crop_ratio removes this systematic bias before computing ITF.

        Returns:
            (MotionStabilityMetrics, num_frames)
        """
        orig_diffs = self._extract_inter_frame_motion(Path(original_path))
        stab_diffs = self._extract_inter_frame_motion(Path(stabilized_path))

        # Align lengths (shorter video determines comparison window)
        n = min(len(orig_diffs), len(stab_diffs))
        orig_diffs = orig_diffs[:n]
        stab_diffs = stab_diffs[:n]

        # Remove crop+resize scale amplification from measured translations.
        # After cropping to crop_ratio and resizing back to full resolution,
        # any residual pixel motion appears (1/crop_ratio) times larger.
        if crop_ratio < 1.0 and len(stab_diffs) > 0:
            stab_diffs = stab_diffs.copy()
            stab_diffs[:, :2] *= crop_ratio   # dx, dy only; angle is not amplified

        metrics = self._build_metrics(orig_diffs, stab_diffs)
        return metrics, n + 1   # num_frames = num_transitions + 1

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _build_metrics(
        self,
        orig_diffs: np.ndarray,
        stab_diffs: np.ndarray,
    ) -> MotionStabilityMetrics:
        """Compute all metric values from two (N, 3) inter-frame diff arrays."""
        var_dx_orig = float(np.var(orig_diffs[:, 0]))
        var_dy_orig = float(np.var(orig_diffs[:, 1]))
        var_da_orig = float(np.var(orig_diffs[:, 2]))

        var_dx_stab = float(np.var(stab_diffs[:, 0]))
        var_dy_stab = float(np.var(stab_diffs[:, 1]))
        var_da_stab = float(np.var(stab_diffs[:, 2]))

        std_orig = _std_translation(orig_diffs)
        std_stab = _std_translation(stab_diffs)
        itf = (std_stab / std_orig) if std_orig > 1e-9 else 0.0

        return MotionStabilityMetrics(
            var_dx_original=var_dx_orig,
            var_dy_original=var_dy_orig,
            var_da_original=var_da_orig,
            var_dx_stabilized=var_dx_stab,
            var_dy_stabilized=var_dy_stab,
            var_da_stabilized=var_da_stab,
            itf=itf,
            var_reduction_dx=_var_reduction(var_dx_orig, var_dx_stab),
            var_reduction_dy=_var_reduction(var_dy_orig, var_dy_stab),
            var_reduction_da=_var_reduction(var_da_orig, var_da_stab),
        )

    def _extract_inter_frame_motion(self, video_path: Path) -> np.ndarray:
        """
        Extract per-frame inter-frame motion [dx, dy, angle_deg] from a video.

        For each consecutive frame pair (i, i+1):
          1. Detect up to 200 Shi-Tomasi corners in frame i.
          2. Track them into frame i+1 with Lucas-Kanade pyramidal flow.
          3. Estimate a partial affine transform (RANSAC) from tracked points.
          4. Extract dx, dy, angle_deg from the affine matrix.

        Falls back to [0, 0, 0] for any frame pair where estimation fails or
        fewer than 4 points are available.

        Args:
            video_path: Path to a video file.

        Returns:
            Array of shape (N-1, 3) — one row per consecutive frame pair.

        Raises:
            IOError: If the video file cannot be opened.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        diffs: List[List[float]] = []
        prev_gray: np.ndarray | None = None

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if prev_gray is not None:
                    motion = self._estimate_motion(prev_gray, gray)
                    diffs.append(motion)

                prev_gray = gray
        finally:
            cap.release()

        return np.array(diffs, dtype=np.float64) if diffs else np.zeros((0, 3))

    def _estimate_motion(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
    ) -> List[float]:
        """
        Estimate inter-frame motion between two grayscale frames.

        Returns [dx, dy, angle_deg] or [0, 0, 0] if estimation fails.
        """
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, **self._FEATURE_PARAMS)
        if prev_pts is None or len(prev_pts) < 4:
            return [0.0, 0.0, 0.0]

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, prev_pts, None, **self._LK_PARAMS
        )

        mask = status.ravel() == 1
        src = prev_pts[mask]
        dst = curr_pts[mask]

        if len(src) < 4:
            return [0.0, 0.0, 0.0]

        matrix, _ = cv2.estimateAffinePartial2D(
            src, dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            confidence=0.99,
        )

        if matrix is None:
            return [0.0, 0.0, 0.0]

        dx = float(matrix[0, 2])
        dy = float(matrix[1, 2])
        angle_deg = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        return [dx, dy, angle_deg]
