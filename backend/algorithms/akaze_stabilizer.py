"""
AKAZE-based video stabilization implementation.

This module implements video stabilization using AKAZE (Accelerated-KAZE)
feature detection and matching with trajectory smoothing.

Algorithm Overview:
1. Detect AKAZE features in consecutive frames
2. Match features using Brute Force (L2/Hamming) or FLANN matcher
3. Estimate motion (homography/affine/euclidean) using RANSAC
4. Accumulate camera trajectory
5. Smooth trajectory using selected filter (moving average, Gaussian, Kalman)
6. Compute stabilizing transformations
7. Warp frames and handle borders

Key differences from ORB:
- AKAZE uses nonlinear scale space (Modified Local Difference Binary descriptors)
- Binary descriptor variant (MLDB) → Hamming norm; float variant (KAZE) → L2 norm
- More robust to illumination changes and nonlinear transformations
- Slightly slower than ORB but more accurate in challenging scenes

References:
- Alcantarilla, P.F., et al. "Fast Explicit Diffusion for Accelerated Features in
  Nonlinear Scale Spaces." BMVC 2013.
- Alcantarilla, P.F., et al. "KAZE Features." ECCV 2012.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass
import time
import logging

from backend.algorithms.base import VideoStabilizer, StabilizationResult
from backend.algorithms.config import AKAZEConfig
from backend.core.video_reader import VideoReader
from backend.core.video_writer import VideoWriter
from backend.core.exceptions import (
    InsufficientFeaturesError,
    MotionEstimationError,
    VideoReadError
)
from backend.processors.motion_estimator import MotionEstimator
from backend.processors.motion_smoother import MotionSmoother
from backend.processors.frame_warper import FrameWarper
from backend.processors.border_handler import BorderHandler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# AKAZE descriptor types that produce binary (Hamming) vs float (L2) descriptors
_BINARY_DESCRIPTOR_TYPES = {
    cv2.AKAZE_DESCRIPTOR_MLDB,
    cv2.AKAZE_DESCRIPTOR_MLDB_UPRIGHT,
}


@dataclass
class TransformationData:
    """Store transformation matrix and metadata for each frame."""
    matrix: np.ndarray
    num_matches: int
    inlier_ratio: float
    frame_index: int
    timestamp: float


class AKAZEStabilizer(VideoStabilizer):
    """
    AKAZE-based video stabilization using feature matching and trajectory smoothing.

    Supports both binary (MLDB) and float (KAZE) descriptor variants.
    The matcher norm is selected automatically based on descriptor_type.

    Example:
        >>> config = AKAZEConfig(threshold=0.001, smoothing_method='gaussian')
        >>> stabilizer = AKAZEStabilizer(config)
        >>> result = stabilizer.stabilize_video('input.avi', 'output.mp4')
        >>> print(result)
    """

    def __init__(self, config: AKAZEConfig):
        """
        Initialize AKAZE stabilizer with configuration.

        Args:
            config: AKAZE configuration object
        """
        super().__init__(config)
        self.config: AKAZEConfig = config

        self._init_akaze_detector()
        self._init_matcher()

        self.motion_estimator = MotionEstimator(
            method=config.estimation_method,
            ransac_threshold=config.ransac_reproj_threshold,
            confidence=config.ransac_confidence,
            max_iterations=config.max_iterations
        )

        self.motion_smoother = MotionSmoother(
            method=config.smoothing_method,
            radius=config.smoothing_radius,
            gaussian_sigma=config.gaussian_sigma,
            kalman_process_noise=config.kalman_process_noise,
            kalman_measurement_noise=config.kalman_measurement_noise
        )

        self.frame_warper = FrameWarper(resize_factor=config.resize_factor)
        self.border_handler = BorderHandler(
            border_type=config.border_type,
            crop_ratio=config.crop_ratio
        )

        # Internal state
        self.trajectory: List[np.ndarray] = []
        self.smoothed_trajectory: List[np.ndarray] = []
        self.transforms: List[TransformationData] = []
        self.prev_gray = None
        self.prev_keypoints = None
        self.prev_descriptors = None

        desc_name = "binary (MLDB)" if self._is_binary else "float (KAZE)"
        logger.info(
            f"Initialized AKAZEStabilizer: threshold={config.threshold}, "
            f"descriptor={desc_name}, smoothing={config.smoothing_method}"
        )

    def _validate_config(self) -> None:
        """Validation is handled in AKAZEConfig.__post_init__."""
        pass

    def _init_akaze_detector(self) -> None:
        """Initialize AKAZE feature detector."""
        self.akaze = cv2.AKAZE_create(
            descriptor_type=self.config.descriptor_type,
            descriptor_size=self.config.descriptor_size,
            descriptor_channels=self.config.descriptor_channels,
            threshold=self.config.threshold,
            nOctaves=self.config.n_octaves,
            nOctaveLayers=self.config.n_octave_layers,
            diffusivity=self.config.diffusivity
        )
        self._is_binary = self.config.descriptor_type in _BINARY_DESCRIPTOR_TYPES

    def _init_matcher(self) -> None:
        """
        Initialize feature matcher.

        Binary descriptors (MLDB) → Hamming norm.
        Float descriptors (KAZE)  → L2 norm.
        """
        norm_type = cv2.NORM_HAMMING if self._is_binary else cv2.NORM_L2

        if self.config.matcher_type == 'BF':
            self.matcher = cv2.BFMatcher(norm_type, crossCheck=self.config.cross_check)
        else:
            # FLANN for binary descriptors uses LSH; for float descriptors uses KDTree
            if self._is_binary:
                FLANN_INDEX_LSH = 6
                index_params = dict(
                    algorithm=FLANN_INDEX_LSH,
                    table_number=6,
                    key_size=12,
                    multi_probe_level=1
                )
            else:
                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def stabilize_video(
        self,
        input_path: Path,
        output_path: Optional[Path] = None
    ) -> StabilizationResult:
        """
        Stabilize a video file using AKAZE features.

        Three-pass processing:
        1. Analyze video and compute camera trajectory
        2. Smooth trajectory using selected filter
        3. Apply stabilization by warping frames

        Args:
            input_path: Path to input unstable video
            output_path: Path to save stabilized video

        Returns:
            StabilizationResult with metrics and statistics
        """
        start_time = time.time()
        self.reset()

        input_path = Path(input_path)
        if not input_path.exists():
            raise VideoReadError(f"Input video not found: {input_path}")

        output_path = output_path or self.config.output_path
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_akaze_stabilized.mp4"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Stabilizing video: {input_path}")
        logger.info(f"Output will be saved to: {output_path}")

        try:
            # Phase 1: Compute trajectory
            logger.info("Phase 1: Computing camera trajectory...")
            reader = VideoReader(input_path)
            self._compute_trajectory(reader)
            reader.close()

            if not self.trajectory:
                raise MotionEstimationError("Failed to compute trajectory")

            # Phase 2: Smooth trajectory
            logger.info(f"Phase 2: Smoothing trajectory with {self.config.smoothing_method}...")
            self._smooth_trajectory()

            # Phase 3: Apply stabilization
            logger.info("Phase 3: Applying stabilization...")
            reader = VideoReader(input_path)
            writer = VideoWriter(
                output_path,
                fps=self.config.fps or reader.fps,
                frame_size=reader.frame_size,
                codec=self.config.codec
            )

            num_processed, num_failed = self._apply_stabilization(reader, writer)

            reader.close()
            writer.close()

            processing_time = time.time() - start_time
            avg_features = np.mean([t.num_matches for t in self.transforms]) if self.transforms else 0
            avg_inlier_ratio = float(np.mean([t.inlier_ratio for t in self.transforms])) if self.transforms else 0.0
            distortion_score = self._compute_distortion_score(self.transforms)
            smoothness = self.motion_smoother.compute_smoothness_metric(
                self.trajectory, self.smoothed_trajectory
            )

            result = StabilizationResult(
                success=True,
                output_path=output_path,
                num_frames_processed=num_processed,
                num_frames_failed=num_failed,
                avg_features_detected=avg_features,
                avg_matches=avg_features,
                avg_inlier_ratio=avg_inlier_ratio,
                distortion_score=distortion_score,
                processing_time=processing_time,
                trajectory_smoothness=smoothness
            )

            logger.info(f"Stabilization complete: {num_processed} frames in {processing_time:.2f}s")
            logger.info(f"Trajectory smoothness: {smoothness:.3f}")

            return result

        except Exception as e:
            logger.error(f"Stabilization failed: {e}", exc_info=True)
            return StabilizationResult(
                success=False,
                output_path=None,
                num_frames_processed=0,
                num_frames_failed=0,
                avg_features_detected=0,
                avg_matches=0,
                processing_time=time.time() - start_time,
                error_log=[str(e)]
            )

    def _compute_trajectory(self, reader: VideoReader) -> None:
        """
        Compute camera trajectory from frame-to-frame transformations.

        Args:
            reader: VideoReader instance for input video
        """
        frame_idx = 0
        if self.config.estimation_method == 'homography':
            cumulative_transform = np.eye(3, dtype=np.float32)
        else:
            cumulative_transform = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

        # Frame 0 is the reference
        self.trajectory.append(np.zeros(3, dtype=np.float32))

        for frame in reader:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            keypoints, descriptors = self.akaze.detectAndCompute(gray, None)

            if self.prev_gray is not None:
                try:
                    if self.prev_descriptors is None or descriptors is None:
                        raise InsufficientFeaturesError(
                            f"Frame {frame_idx}: No descriptors available"
                        )

                    if len(keypoints) < self.config.min_match_count:
                        raise InsufficientFeaturesError(
                            f"Frame {frame_idx}: Only {len(keypoints)} features detected"
                        )

                    matches = self._match_features(self.prev_descriptors, descriptors)

                    if len(matches) < self.config.min_match_count:
                        raise InsufficientFeaturesError(
                            f"Frame {frame_idx}: Only {len(matches)} matches found"
                        )

                    src_pts = np.float32([self.prev_keypoints[m.queryIdx].pt for m in matches])
                    dst_pts = np.float32([keypoints[m.trainIdx].pt for m in matches])

                    transform_matrix, inlier_mask = self.motion_estimator.estimate_with_inliers(src_pts, dst_pts)
                    inlier_ratio = float(np.sum(inlier_mask) / len(inlier_mask)) if inlier_mask is not None else 1.0

                    cumulative_transform = self._accumulate_transform(
                        cumulative_transform, transform_matrix
                    )

                    self.transforms.append(TransformationData(
                        matrix=transform_matrix.copy(),
                        num_matches=len(matches),
                        inlier_ratio=inlier_ratio,
                        frame_index=frame_idx,
                        timestamp=frame_idx / reader.fps
                    ))

                    trajectory_params = self._extract_trajectory_params(cumulative_transform)
                    self.trajectory.append(trajectory_params)

                    if self.config.verbose and frame_idx % 30 == 0:
                        params = self.motion_estimator.get_transformation_params(transform_matrix)
                        logger.debug(
                            f"Frame {frame_idx}: {len(matches)} matches, "
                            f"dx={params['dx']:.2f}, dy={params['dy']:.2f}, "
                            f"angle={params.get('angle', 0):.2f}°"
                        )

                except (InsufficientFeaturesError, MotionEstimationError) as e:
                    logger.warning(f"Frame {frame_idx}: {e}")
                    if self.config.estimation_method == 'homography':
                        identity = np.eye(3, dtype=np.float32)
                    else:
                        identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

                    self.transforms.append(TransformationData(
                        matrix=identity,
                        num_matches=0,
                        inlier_ratio=0.0,
                        frame_index=frame_idx,
                        timestamp=frame_idx / reader.fps
                    ))
                    self.trajectory.append(self.trajectory[-1].copy())

            self.prev_gray = gray
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            frame_idx += 1

        logger.info(f"Computed trajectory for {len(self.trajectory)} frames")

    def _match_features(
        self,
        descriptors1: np.ndarray,
        descriptors2: np.ndarray
    ) -> List:
        """
        Match features between two frames.

        For float descriptors (KAZE variant), descriptors must be cast to float32
        before matching with BFMatcher/FLANN.

        Args:
            descriptors1: Descriptors from previous frame
            descriptors2: Descriptors from current frame

        Returns:
            List of good matches
        """
        # FLANN and BFMatcher with L2 require float32
        if not self._is_binary:
            descriptors1 = descriptors1.astype(np.float32)
            descriptors2 = descriptors2.astype(np.float32)

        if self.config.cross_check:
            matches = self.matcher.match(descriptors1, descriptors2)
        else:
            knn_matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
            matches = []
            for match_pair in knn_matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < self.config.match_ratio_threshold * n.distance:
                        matches.append(m)

        return matches

    def _accumulate_transform(
        self,
        cumulative: np.ndarray,
        current: np.ndarray
    ) -> np.ndarray:
        """Accumulate transformation matrices."""
        if self.config.estimation_method == 'homography':
            return cumulative @ current
        else:
            cum_3x3 = np.vstack([cumulative, [0, 0, 1]])
            cur_3x3 = np.vstack([current, [0, 0, 1]])
            return (cum_3x3 @ cur_3x3)[:2, :]

    def _extract_trajectory_params(self, transform: np.ndarray) -> np.ndarray:
        """Extract [dx, dy, angle] trajectory parameters from transformation matrix."""
        params = self.motion_estimator.get_transformation_params(transform)
        return np.array([
            params['dx'],
            params['dy'],
            params.get('angle', 0.0)
        ], dtype=np.float32)

    def _smooth_trajectory(self) -> None:
        """Smooth camera trajectory using selected smoothing method."""
        if not self.trajectory:
            logger.warning("No trajectory to smooth")
            return
        self.smoothed_trajectory = self.motion_smoother.smooth(self.trajectory)
        logger.info(f"Smoothed {len(self.smoothed_trajectory)} trajectory points")

    def _apply_stabilization(
        self,
        reader: VideoReader,
        writer: VideoWriter
    ) -> Tuple[int, int]:
        """
        Apply stabilization by warping frames with smoothed transformations.

        Args:
            reader: VideoReader for input video
            writer: VideoWriter for output video

        Returns:
            Tuple of (num_processed, num_failed) frames
        """
        num_processed = 0
        num_failed = 0
        W, H = reader.frame_size

        _CV2_BORDER = {
            'black':     cv2.BORDER_CONSTANT,
            'reflect':   cv2.BORDER_REFLECT_101,
            'replicate': cv2.BORDER_REPLICATE,
        }
        cv2_border = _CV2_BORDER[self.config.border_type]

        diffs = [
            self.smoothed_trajectory[i] - self.trajectory[i]
            for i in range(len(self.trajectory))
        ]
        _CROP_PRESETS = {'minimal': 75, 'medium': 85, 'maximum': 95}
        pct = _CROP_PRESETS.get(self.config.crop_preset, 85)

        if diffs:
            pdx = float(np.percentile([abs(d[0]) for d in diffs], pct))
            pdy = float(np.percentile([abs(d[1]) for d in diffs], pct))
        else:
            pdx, pdy = 0.0, 0.0

        cr_x = max(0.60, 1.0 - 2.0 * pdx / W)
        cr_y = max(0.60, 1.0 - 2.0 * pdy / H)
        crop_ratio = min(cr_x, cr_y)
        crop_w = int(W * crop_ratio)
        crop_h = int(H * crop_ratio)
        x0 = (W - crop_w) // 2
        y0 = (H - crop_h) // 2
        self.actual_crop_ratio = crop_ratio

        logger.info(
            f"Border: {self.config.border_type}  preset={self.config.crop_preset}  "
            f"ratio={crop_ratio:.2f}  (p{pct} dx={pdx:.1f}px, dy={pdy:.1f}px)"
        )

        for frame_idx, frame in enumerate(reader):
            try:
                if frame_idx >= len(self.trajectory):
                    logger.warning(f"Frame {frame_idx}: No trajectory data")
                    num_failed += 1
                    continue

                diff = self.smoothed_trajectory[frame_idx] - self.trajectory[frame_idx]
                transform = self._reconstruct_transform(diff, cx=W / 2, cy=H / 2)

                warped = self.frame_warper.warp(
                    frame,
                    transform,
                    output_size=(W, H),
                    border_mode=cv2_border
                )

                cropped = warped[y0:y0 + crop_h, x0:x0 + crop_w]
                processed = cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LINEAR)

                writer.write_frame(processed)
                num_processed += 1

                if self.config.verbose and frame_idx % 30 == 0:
                    logger.debug(f"Processed frame {frame_idx}/{reader.frame_count}")

            except Exception as e:
                logger.warning(f"Frame {frame_idx}: Failed to stabilize - {e}")
                num_failed += 1

        return num_processed, num_failed

    def _reconstruct_transform(
        self,
        diff: np.ndarray,
        cx: float = 0.0,
        cy: float = 0.0
    ) -> np.ndarray:
        """
        Reconstruct correction transformation from trajectory difference.

        Rotation is applied around the frame center to avoid spurious translation.

        Args:
            diff: Trajectory difference [dx, dy, angle_deg]
            cx: Horizontal frame center
            cy: Vertical frame center

        Returns:
            Transformation matrix (2x3 affine or 3x3 homography)
        """
        dx, dy, angle_deg = diff
        angle = np.radians(angle_deg)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        tx = (1 - cos_a) * cx + sin_a * cy + dx
        ty = -sin_a * cx + (1 - cos_a) * cy + dy

        if self.config.estimation_method == 'homography':
            return np.array([
                [cos_a, -sin_a, tx],
                [sin_a,  cos_a, ty],
                [0,      0,     1]
            ], dtype=np.float32)
        else:
            return np.array([
                [cos_a, -sin_a, tx],
                [sin_a,  cos_a, ty]
            ], dtype=np.float32)

    def stabilize_frame(
        self,
        frame: np.ndarray,
        prev_frame: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Stabilize a single frame (real-time mode, no trajectory smoothing).

        Args:
            frame: Current frame
            prev_frame: Previous frame (unused, kept for interface compatibility)

        Returns:
            Stabilized frame
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return frame

        keypoints, descriptors = self.akaze.detectAndCompute(gray, None)

        if descriptors is None or len(keypoints) < self.config.min_match_count:
            self.prev_gray = gray
            return frame

        if self.prev_descriptors is not None:
            matches = self._match_features(self.prev_descriptors, descriptors)

            if len(matches) >= self.config.min_match_count:
                src_pts = np.float32([self.prev_keypoints[m.queryIdx].pt for m in matches])
                dst_pts = np.float32([keypoints[m.trainIdx].pt for m in matches])

                try:
                    transform = self.motion_estimator.estimate(src_pts, dst_pts)

                    if self.config.estimation_method == 'homography':
                        transform_inv = np.linalg.inv(transform)
                    else:
                        transform_3x3 = np.vstack([transform, [0, 0, 1]])
                        transform_inv = np.linalg.inv(transform_3x3)[:2, :]

                    border_mode = self.border_handler.get_border_mode()
                    stabilized = self.frame_warper.warp(
                        frame, transform_inv, border_mode=border_mode
                    )
                    stabilized = self.border_handler.process(stabilized)

                    self.prev_gray = gray
                    self.prev_keypoints = keypoints
                    self.prev_descriptors = descriptors

                    return stabilized

                except MotionEstimationError:
                    pass

        self.prev_gray = gray
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors

        return frame

    def reset(self) -> None:
        """Reset internal state to process a new video."""
        self.trajectory = []
        self.smoothed_trajectory = []
        self.transforms = []
        self.prev_gray = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        logger.debug("AKAZEStabilizer state reset")
