"""
Frame transformation and warping for video stabilization.

This module applies geometric transformations to video frames
to correct for camera motion.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class FrameWarper:
    """
    Apply geometric transformations to video frames.

    Supports both affine and perspective (homography) transformations
    with optional frame resizing for performance.

    Example:
        >>> warper = FrameWarper()
        >>> transform = np.array([[1, 0, 10], [0, 1, 5]], dtype=np.float32)
        >>> warped = warper.warp_affine(frame, transform)
    """

    def __init__(self, resize_factor: float = 1.0):
        """
        Initialize frame warper.

        Args:
            resize_factor: Scale factor for frames (1.0 = original size)
        """
        self.resize_factor = resize_factor

    def warp_affine(
        self,
        frame: np.ndarray,
        transform: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None,
        border_mode: int = cv2.BORDER_REPLICATE,
        border_value: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Apply affine transformation to frame.

        Args:
            frame: Input frame as numpy array (H, W, 3)
            transform: Affine transformation matrix (2, 3)
            output_size: Output frame size as (width, height).
                        If None, uses input frame size
            border_mode: OpenCV border mode for pixels outside frame
            border_value: Border color for cv2.BORDER_CONSTANT mode

        Returns:
            Warped frame as numpy array

        Example:
            >>> warper = FrameWarper()
            >>> frame = np.zeros((480, 640, 3), dtype=np.uint8)
            >>> transform = np.array([[1, 0, 10], [0, 1, 5]], dtype=np.float32)
            >>> warped = warper.warp_affine(frame, transform)
        """
        h, w = frame.shape[:2]

        if output_size is None:
            output_size = (w, h)

        # Apply resize factor if specified
        if self.resize_factor != 1.0:
            # Resize frame
            new_w = int(w * self.resize_factor)
            new_h = int(h * self.resize_factor)
            frame = cv2.resize(frame, (new_w, new_h))

            # Scale transformation matrix
            scale_matrix = np.array([
                [self.resize_factor, 0, 0],
                [0, self.resize_factor, 0]
            ], dtype=np.float32)
            transform = scale_matrix @ np.vstack([transform, [0, 0, 1]])
            transform = transform[:2, :]

            # Scale output size
            output_size = (
                int(output_size[0] * self.resize_factor),
                int(output_size[1] * self.resize_factor)
            )

        # Apply affine warp
        warped = cv2.warpAffine(
            frame,
            transform,
            output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
            borderValue=border_value
        )

        return warped

    def warp_perspective(
        self,
        frame: np.ndarray,
        transform: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None,
        border_mode: int = cv2.BORDER_REPLICATE,
        border_value: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Apply perspective transformation (homography) to frame.

        Args:
            frame: Input frame as numpy array (H, W, 3)
            transform: Homography matrix (3, 3)
            output_size: Output frame size as (width, height).
                        If None, uses input frame size
            border_mode: OpenCV border mode for pixels outside frame
            border_value: Border color for cv2.BORDER_CONSTANT mode

        Returns:
            Warped frame as numpy array

        Example:
            >>> warper = FrameWarper()
            >>> frame = np.zeros((480, 640, 3), dtype=np.uint8)
            >>> transform = np.eye(3, dtype=np.float32)
            >>> warped = warper.warp_perspective(frame, transform)
        """
        h, w = frame.shape[:2]

        if output_size is None:
            output_size = (w, h)

        # Apply resize factor if specified
        if self.resize_factor != 1.0:
            # Resize frame
            new_w = int(w * self.resize_factor)
            new_h = int(h * self.resize_factor)
            frame = cv2.resize(frame, (new_w, new_h))

            # Scale transformation matrix
            scale_matrix = np.array([
                [self.resize_factor, 0, 0],
                [0, self.resize_factor, 0],
                [0, 0, 1]
            ], dtype=np.float32)
            transform = scale_matrix @ transform

            # Scale output size
            output_size = (
                int(output_size[0] * self.resize_factor),
                int(output_size[1] * self.resize_factor)
            )

        # Apply perspective warp
        warped = cv2.warpPerspective(
            frame,
            transform,
            output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
            borderValue=border_value
        )

        return warped

    def warp(
        self,
        frame: np.ndarray,
        transform: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None,
        border_mode: int = cv2.BORDER_REPLICATE,
        border_value: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Apply transformation to frame (auto-detects affine vs perspective).

        Args:
            frame: Input frame as numpy array (H, W, 3)
            transform: Transformation matrix (2x3 for affine, 3x3 for perspective)
            output_size: Output frame size as (width, height)
            border_mode: OpenCV border mode
            border_value: Border color

        Returns:
            Warped frame as numpy array

        Example:
            >>> warper = FrameWarper()
            >>> affine_transform = np.array([[1, 0, 10], [0, 1, 5]], dtype=np.float32)
            >>> warped = warper.warp(frame, affine_transform)
        """
        if transform.shape == (2, 3):
            # Affine transformation
            return self.warp_affine(
                frame, transform, output_size,
                border_mode, border_value
            )
        elif transform.shape == (3, 3):
            # Perspective transformation
            return self.warp_perspective(
                frame, transform, output_size,
                border_mode, border_value
            )
        else:
            raise ValueError(
                f"Invalid transformation matrix shape: {transform.shape}. "
                f"Expected (2, 3) for affine or (3, 3) for perspective."
            )

    def __repr__(self) -> str:
        """String representation of frame warper."""
        return f"FrameWarper(resize_factor={self.resize_factor})"
