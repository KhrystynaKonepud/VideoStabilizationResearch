"""
Motion estimation between video frames using RANSAC.

This module provides robust motion estimation using feature correspondences
and RANSAC-based outlier rejection.
"""

import cv2
import numpy as np
from typing import Literal
from backend.core.exceptions import MotionEstimationError


class MotionEstimator:
    """
    Estimate camera motion between frames using RANSAC.

    This class supports multiple transformation models:
    - Homography: Full perspective transformation (8 DOF)
    - Affine: Affine transformation (6 DOF) - translation, rotation, scale, shear
    - Euclidean: Rigid transformation (3 DOF) - translation, rotation only

    Example:
        >>> estimator = MotionEstimator(method='affine')
        >>> src_points = np.array([[10, 20], [30, 40], ...])
        >>> dst_points = np.array([[12, 22], [32, 42], ...])
        >>> transform = estimator.estimate(src_points, dst_points)
    """

    def __init__(
        self,
        method: Literal['homography', 'affine', 'euclidean'] = 'affine',
        ransac_threshold: float = 3.0,
        confidence: float = 0.995,
        max_iterations: int = 2000
    ):
        """
        Initialize motion estimator.

        Args:
            method: Transformation type to estimate
                - 'homography': 8 DOF perspective transform
                - 'affine': 6 DOF affine transform (recommended)
                - 'euclidean': 3 DOF rigid transform
            ransac_threshold: RANSAC reprojection error threshold in pixels
            confidence: RANSAC confidence level (0-1)
            max_iterations: Maximum RANSAC iterations
        """
        self.method = method
        self.ransac_threshold = ransac_threshold
        self.confidence = confidence
        self.max_iterations = max_iterations

    def estimate(
        self,
        src_points: np.ndarray,
        dst_points: np.ndarray
    ) -> np.ndarray:
        """
        Estimate transformation from source to destination points.

        Args:
            src_points: Source point coordinates as (N, 2) array
            dst_points: Destination point coordinates as (N, 2) array

        Returns:
            Transformation matrix:
            - (3, 3) for homography
            - (2, 3) for affine/euclidean

        Raises:
            MotionEstimationError: If estimation fails or insufficient points

        Example:
            >>> estimator = MotionEstimator()
            >>> src = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
            >>> dst = np.array([[0.1, 0.1], [1.1, 0.1], [0.1, 1.1], [1.1, 1.1]], dtype=np.float32)
            >>> transform = estimator.estimate(src, dst)
            >>> print(transform.shape)  # (2, 3) for affine
        """
        # Validate input
        if len(src_points) < 4:
            raise MotionEstimationError(
                f"Need at least 4 points for {self.method}, got {len(src_points)}"
            )

        if len(src_points) != len(dst_points):
            raise MotionEstimationError(
                f"Number of source and destination points must match: "
                f"{len(src_points)} vs {len(dst_points)}"
            )

        # Ensure points are float32
        src_points = np.asarray(src_points, dtype=np.float32)
        dst_points = np.asarray(dst_points, dtype=np.float32)

        try:
            if self.method == 'homography':
                matrix, mask = cv2.findHomography(
                    src_points,
                    dst_points,
                    cv2.RANSAC,
                    self.ransac_threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence
                )

            elif self.method == 'affine':
                matrix, mask = cv2.estimateAffine2D(
                    src_points,
                    dst_points,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence
                )

            else:  # euclidean
                matrix, mask = cv2.estimateAffinePartial2D(
                    src_points,
                    dst_points,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence
                )

            if matrix is None:
                raise MotionEstimationError(
                    f"RANSAC failed to find {self.method} transformation. "
                    f"Try adjusting ransac_threshold or ensure better feature matches."
                )

            # Check if we have enough inliers
            if mask is not None:
                inlier_count = np.sum(mask)
                inlier_ratio = inlier_count / len(mask)

                if inlier_ratio < 0.1:  # Less than 10% inliers
                    raise MotionEstimationError(
                        f"Too few inliers: {inlier_count}/{len(mask)} ({inlier_ratio:.1%})"
                    )

            return matrix

        except cv2.error as e:
            raise MotionEstimationError(f"OpenCV error during motion estimation: {e}")

    def estimate_with_inliers(
        self,
        src_points: np.ndarray,
        dst_points: np.ndarray
    ):
        """
        Same as estimate() but also returns the RANSAC inlier mask.

        Args:
            src_points: Source point coordinates as (N, 2) array
            dst_points: Destination point coordinates as (N, 2) array

        Returns:
            Tuple of (matrix, inlier_mask) where inlier_mask is a boolean
            numpy array of shape (N,). Returns (matrix, None) if mask is
            unavailable.

        Raises:
            MotionEstimationError: If estimation fails
        """
        src_points = np.asarray(src_points, dtype=np.float32)
        dst_points = np.asarray(dst_points, dtype=np.float32)

        if len(src_points) < 4:
            raise MotionEstimationError(
                f"Need at least 4 points for {self.method}, got {len(src_points)}"
            )

        try:
            if self.method == 'homography':
                matrix, mask = cv2.findHomography(
                    src_points, dst_points,
                    cv2.RANSAC, self.ransac_threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence
                )
            elif self.method == 'affine':
                matrix, mask = cv2.estimateAffine2D(
                    src_points, dst_points,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence
                )
            else:  # euclidean
                matrix, mask = cv2.estimateAffinePartial2D(
                    src_points, dst_points,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.ransac_threshold,
                    maxIters=self.max_iterations,
                    confidence=self.confidence
                )

            if matrix is None:
                raise MotionEstimationError(
                    f"RANSAC failed to find {self.method} transformation."
                )

            if mask is not None:
                inlier_mask = mask.ravel().astype(bool)
                if np.sum(inlier_mask) / len(inlier_mask) < 0.1:
                    raise MotionEstimationError(
                        f"Too few inliers: {np.sum(inlier_mask)}/{len(inlier_mask)}"
                    )
            else:
                inlier_mask = None

            return matrix, inlier_mask

        except cv2.error as e:
            raise MotionEstimationError(f"OpenCV error during motion estimation: {e}")

    def get_transformation_params(self, matrix: np.ndarray) -> dict:
        """
        Extract transformation parameters from matrix.

        Args:
            matrix: Transformation matrix (2x3 or 3x3)

        Returns:
            Dictionary with transformation parameters:
            - dx, dy: Translation
            - angle: Rotation in degrees (for affine/euclidean)
            - scale_x, scale_y: Scale factors (for affine)

        Example:
            >>> estimator = MotionEstimator(method='affine')
            >>> matrix = estimator.estimate(src_points, dst_points)
            >>> params = estimator.get_transformation_params(matrix)
            >>> print(f"Translation: ({params['dx']:.2f}, {params['dy']:.2f})")
            >>> print(f"Rotation: {params['angle']:.2f} degrees")
        """
        params = {}

        if self.method == 'homography':
            # Extract approximate translation from homography
            params['dx'] = matrix[0, 2]
            params['dy'] = matrix[1, 2]
        else:
            # Affine or Euclidean
            params['dx'] = matrix[0, 2]
            params['dy'] = matrix[1, 2]

            # Extract rotation angle
            angle_rad = np.arctan2(matrix[1, 0], matrix[0, 0])
            params['angle'] = np.degrees(angle_rad)

            # Extract scale (only meaningful for affine, not euclidean)
            if self.method == 'affine':
                params['scale_x'] = np.sqrt(matrix[0, 0]**2 + matrix[1, 0]**2)
                params['scale_y'] = np.sqrt(matrix[0, 1]**2 + matrix[1, 1]**2)
            else:
                params['scale_x'] = 1.0
                params['scale_y'] = 1.0

        return params

    def __repr__(self) -> str:
        """String representation of motion estimator."""
        return (
            f"MotionEstimator(method='{self.method}', "
            f"ransac_threshold={self.ransac_threshold}, "
            f"confidence={self.confidence})"
        )
