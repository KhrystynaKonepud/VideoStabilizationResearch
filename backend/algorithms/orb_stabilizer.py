"""
ORB-based video stabilization implementation.

This module implements video stabilization using ORB (Oriented FAST and Rotated BRIEF)
feature detection and matching with trajectory smoothing.

Algorithm Overview:
1. Detect ORB features in consecutive frames
2. Match features using Brute Force or FLANN matcher
3. Estimate motion (homography/affine/euclidean) using RANSAC
4. Accumulate camera trajectory
5. Smooth trajectory using selected filter (moving average, Gaussian, Kalman)
6. Compute stabilizing transformations
7. Warp frames and handle borders

References:
- Rublee, E., et al. "ORB: An efficient alternative to SIFT or SURF." ICCV 2011.
- Grundmann, M., et al. "Auto-directed video stabilization with robust L1
  optimal camera paths." CVPR 2011.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass
import time
import logging

from backend.algorithms.base import VideoStabilizer, StabilizationResult
from backend.algorithms.config import ORBConfig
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

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TransformationData:
    """Store transformation matrix and metadata for each frame."""
    matrix: np.ndarray
    num_matches: int
    inlier_ratio: float
    frame_index: int
    timestamp: float


class ORBStabilizer(VideoStabilizer):
    """
    ORB-based video stabilization using feature matching and trajectory smoothing.

    This class implements a complete video stabilization pipeline using ORB features.
    It supports multiple motion models (affine, homography, euclidean) and smoothing
    methods (moving average, Gaussian, Kalman filter).

    Example:
        >>> config = ORBConfig(num_features=3000, smoothing_method='moving_average')
        >>> stabilizer = ORBStabilizer(config)
        >>> result = stabilizer.stabilize_video('input.avi', 'output.mp4')
        >>> print(result)
    """

    def __init__(self, config: ORBConfig):
        """
        Initialize ORB stabilizer with configuration.

        Args:
            config: ORB configuration object
        """
        super().__init__(config)
        self.config: ORBConfig = config

        # Initialize components
        self._init_orb_detector()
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

        logger.info(f"Initialized ORBStabilizer with {config.num_features} features, "
                   f"{config.smoothing_method} smoothing")

    def _validate_config(self) -> None:
        """Validate ORB configuration parameters."""
        # Validation is handled in ORBConfig.__post_init__
        pass

    def _init_orb_detector(self) -> None:
        """Initialize ORB feature detector with configuration parameters."""
        score_type = (cv2.ORB_HARRIS_SCORE if self.config.score_type == 'HARRIS'
                     else cv2.ORB_FAST_SCORE)

        self.orb = cv2.ORB_create(
            nfeatures=self.config.num_features,
            scaleFactor=self.config.scale_factor,
            nlevels=self.config.num_levels,
            edgeThreshold=self.config.edge_threshold,
            firstLevel=self.config.first_level,
            WTA_K=self.config.wta_k,
            scoreType=score_type,
            patchSize=self.config.patch_size,
            fastThreshold=self.config.fast_threshold
        )

    def _init_matcher(self) -> None:
        """Initialize feature matcher (Brute Force or FLANN)."""
        if self.config.matcher_type == 'BF':
            norm_type = (cv2.NORM_HAMMING if self.config.norm_type == 'HAMMING'
                        else cv2.NORM_HAMMING2)
            self.matcher = cv2.BFMatcher(norm_type, crossCheck=self.config.cross_check)
        else:
            # FLANN parameters for binary descriptors (ORB)
            FLANN_INDEX_LSH = 6
            index_params = dict(
                algorithm=FLANN_INDEX_LSH,
                table_number=6,
                key_size=12,
                multi_probe_level=1
            )
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def stabilize_video(
        self,
        input_path: Path,
        output_path: Optional[Path] = None
    ) -> StabilizationResult:
        """
        Stabilize a video file using ORB features.

        This method performs three-pass processing:
        1. Analyze video and compute camera trajectory
        2. Smooth trajectory using selected filter
        3. Apply stabilization by warping frames

        Args:
            input_path: Path to input unstable video
            output_path: Path to save stabilized video

        Returns:
            StabilizationResult with metrics and statistics

        Example:
            >>> stabilizer = ORBStabilizer(ORBConfig())
            >>> result = stabilizer.stabilize_video('shaky.avi', 'stable.mp4')
            >>> print(f"Processed {result.num_frames_processed} frames")
        """
        start_time = time.time()
        self.reset()

        # Setup paths
        input_path = Path(input_path)
        if not input_path.exists():
            raise VideoReadError(f"Input video not found: {input_path}")

        output_path = output_path or self.config.output_path
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_stabilized.mp4"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Stabilizing video: {input_path}")
        logger.info(f"Output will be saved to: {output_path}")

        try:
            # Phase 1: Analyze video and compute transformations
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

            # Compute statistics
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

        This method processes all frames and computes the accumulated
        camera trajectory by detecting features, matching them between
        consecutive frames, and estimating motion.

        Args:
            reader: VideoReader instance for input video
        """
        frame_idx = 0
        # Initialize cumulative transform
        if self.config.estimation_method == 'homography':
            cumulative_transform = np.eye(3, dtype=np.float32)
        else:
            cumulative_transform = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

        # Frame 0 is the reference: position = [0, 0, 0]
        self.trajectory.append(np.zeros(3, dtype=np.float32))

        for frame in reader:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Always detect features for every frame (including frame 0)
            keypoints, descriptors = self.orb.detectAndCompute(gray, None)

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

                    # Match with previous frame
                    matches = self._match_features(self.prev_descriptors, descriptors)

                    if len(matches) < self.config.min_match_count:
                        raise InsufficientFeaturesError(
                            f"Frame {frame_idx}: Only {len(matches)} matches found"
                        )

                    # Extract matched point coordinates
                    src_pts = np.float32([self.prev_keypoints[m.queryIdx].pt for m in matches])
                    dst_pts = np.float32([keypoints[m.trainIdx].pt for m in matches])

                    # Estimate motion
                    transform_matrix, inlier_mask = self.motion_estimator.estimate_with_inliers(src_pts, dst_pts)
                    inlier_ratio = float(np.sum(inlier_mask) / len(inlier_mask)) if inlier_mask is not None else 1.0

                    # Accumulate transformation
                    cumulative_transform = self._accumulate_transform(
                        cumulative_transform, transform_matrix
                    )

                    # Store transformation data
                    self.transforms.append(TransformationData(
                        matrix=transform_matrix.copy(),
                        num_matches=len(matches),
                        inlier_ratio=inlier_ratio,
                        frame_index=frame_idx,
                        timestamp=frame_idx / reader.fps
                    ))

                    # Extract trajectory parameters (dx, dy, angle)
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
                    # Use identity transform for failed frames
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

                    # Keep previous trajectory value on failure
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

        Uses either Brute Force or FLANN matcher with Lowe's ratio test.

        Args:
            descriptors1: Descriptors from first frame
            descriptors2: Descriptors from second frame

        Returns:
            List of good matches
        """
        if self.config.cross_check:
            # BruteForce with cross-check
            matches = self.matcher.match(descriptors1, descriptors2)
        else:
            # Use knnMatch with ratio test
            knn_matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
            # Lowe's ratio test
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
        """
        Accumulate transformation matrices.

        Args:
            cumulative: Accumulated transformation
            current: Current frame transformation

        Returns:
            Updated accumulated transformation
        """
        if self.config.estimation_method == 'homography':
            # Homography: H_new = H_cumulative @ H_current
            return cumulative @ current
        else:
            # Affine: Convert to 3x3, multiply, convert back
            cum_3x3 = np.vstack([cumulative, [0, 0, 1]])
            cur_3x3 = np.vstack([current, [0, 0, 1]])
            result_3x3 = cum_3x3 @ cur_3x3
            return result_3x3[:2, :]

    def _extract_trajectory_params(self, transform: np.ndarray) -> np.ndarray:
        """
        Extract trajectory parameters from transformation matrix.

        Args:
            transform: Transformation matrix (2x3 or 3x3)

        Returns:
            Array of [dx, dy, angle] trajectory parameters
        """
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

        All border modes use center crop + resize. crop_preset controls the crop size.
        border_type controls how edge areas are filled during warp:
        - 'black':     black pixels
        - 'reflect':   mirror of frame content (BORDER_REFLECT_101)
        - 'replicate': repeat of the last edge pixel (BORDER_REPLICATE)

        Args:
            reader: VideoReader for input video
            writer: VideoWriter for output video

        Returns:
            Tuple of (num_processed, num_failed) frames
        """
        num_processed = 0
        num_failed = 0
        W, H = reader.frame_size

        # Map border_type to OpenCV constant used during warp
        _CV2_BORDER = {
            'black':     cv2.BORDER_CONSTANT,
            'reflect':   cv2.BORDER_REFLECT_101,
            'replicate': cv2.BORDER_REPLICATE,
        }
        cv2_border = _CV2_BORDER[self.config.border_type]

        # Crop geometry — same for all border modes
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
        self.actual_crop_ratio = crop_ratio   # stored for metrics normalization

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

                # Center crop → resize back to original W×H (all border modes)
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
        Reconstruct correction transformation matrix from trajectory difference.

        Rotation is applied around the frame center (cx, cy) so that angular
        corrections do not introduce a spurious translation proportional to the
        distance from the top-left corner.

        Args:
            diff: Trajectory difference [dx, dy, angle_deg]
            cx:   Horizontal center of the frame (width  / 2)
            cy:   Vertical   center of the frame (height / 2)

        Returns:
            Transformation matrix (2x3 for affine/euclidean, 3x3 for homography)
        """
        dx, dy, angle_deg = diff
        angle = np.radians(angle_deg)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        # Translation that keeps the rotation pivot at the frame center:
        #   T_total = T_back @ R @ T_to_center + pure_translation
        tx = (1 - cos_a) * cx + sin_a * cy + dx
        ty = -sin_a * cx + (1 - cos_a) * cy + dy

        if self.config.estimation_method == 'homography':
            transform = np.array([
                [cos_a, -sin_a, tx],
                [sin_a,  cos_a, ty],
                [0,      0,     1]
            ], dtype=np.float32)
        else:
            transform = np.array([
                [cos_a, -sin_a, tx],
                [sin_a,  cos_a, ty]
            ], dtype=np.float32)

        return transform

    def stabilize_frame(
        self,
        frame: np.ndarray,
        prev_frame: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Stabilize a single frame (for real-time processing).

        Note: This is a simplified version. For full stabilization,
        use stabilize_video() which performs trajectory smoothing.

        Args:
            frame: Current frame
            prev_frame: Previous frame (optional)

        Returns:
            Stabilized frame

        Raises:
            InsufficientFeaturesError: If too few features detected
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return frame

        # Detect features
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        if descriptors is None or len(keypoints) < self.config.min_match_count:
            self.prev_gray = gray
            return frame

        if self.prev_descriptors is not None:
            # Match features
            matches = self._match_features(self.prev_descriptors, descriptors)

            if len(matches) >= self.config.min_match_count:
                # Estimate motion
                src_pts = np.float32([self.prev_keypoints[m.queryIdx].pt for m in matches])
                dst_pts = np.float32([keypoints[m.trainIdx].pt for m in matches])

                try:
                    transform = self.motion_estimator.estimate(src_pts, dst_pts)

                    # Apply inverse transformation for stabilization
                    if self.config.estimation_method == 'homography':
                        transform_inv = np.linalg.inv(transform)
                    else:
                        # Invert affine transform
                        transform_3x3 = np.vstack([transform, [0, 0, 1]])
                        transform_inv = np.linalg.inv(transform_3x3)[:2, :]

                    # Warp frame
                    border_mode = self.border_handler.get_border_mode()
                    stabilized = self.frame_warper.warp(
                        frame,
                        transform_inv,
                        border_mode=border_mode
                    )

                    # Handle borders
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
        logger.debug("Stabilizer state reset")
