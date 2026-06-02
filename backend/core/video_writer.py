"""
Video writing utilities with context manager support.

This module provides a clean interface for writing video files
using OpenCV with automatic resource management.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from backend.core.exceptions import VideoWriteError


class VideoWriter:
    """
    Context manager for writing video files.

    This class wraps OpenCV's VideoWriter with a clean interface
    and automatic resource management.

    Example:
        >>> with VideoWriter('output.mp4', fps=30, frame_size=(640, 480)) as writer:
        ...     for frame in frames:
        ...         writer.write_frame(frame)

    Attributes:
        output_path: Path to output video file
        fps: Frames per second
        frame_size: Tuple of (width, height)
        codec: FourCC codec string
    """

    def __init__(
        self,
        output_path: Path,
        fps: float,
        frame_size: Tuple[int, int],
        codec: str = 'mp4v'
    ):
        """
        Initialize video writer.

        Args:
            output_path: Path for output video file
            fps: Frames per second
            frame_size: Tuple of (width, height) in pixels
            codec: FourCC codec string (default: 'mp4v')

        Raises:
            VideoWriteError: If video writer cannot be initialized

        Supported codecs:
            - 'mp4v': MPEG-4 (default, good compatibility)
            - 'xvid': Xvid MPEG-4
            - 'avc1': H.264
            - 'MJPG': Motion JPEG
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec

        # Create output directory if it doesn't exist
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert codec string to FourCC code
        fourcc = cv2.VideoWriter_fourcc(*codec)

        # Initialize VideoWriter
        self.writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            frame_size
        )

        if not self.writer.isOpened():
            raise VideoWriteError(
                f"Cannot create video writer for: {output_path}\n"
                f"FPS: {fps}, Size: {frame_size}, Codec: {codec}"
            )

        # Internal state
        self._frames_written = 0

    def write_frame(self, frame: np.ndarray) -> bool:
        """
        Write single frame to video.

        Args:
            frame: Frame as numpy array (H, W, 3) in BGR format

        Returns:
            True if frame was written successfully

        Raises:
            VideoWriteError: If frame has wrong dimensions

        Example:
            >>> writer = VideoWriter('output.mp4', 30, (640, 480))
            >>> frame = np.zeros((480, 640, 3), dtype=np.uint8)
            >>> writer.write_frame(frame)
        """
        # Validate frame dimensions
        if frame.shape[:2][::-1] != self.frame_size:
            expected_h, expected_w = self.frame_size[1], self.frame_size[0]
            actual_h, actual_w = frame.shape[:2]
            raise VideoWriteError(
                f"Frame size mismatch: expected ({expected_w}, {expected_h}), "
                f"got ({actual_w}, {actual_h})"
            )

        # Write frame
        self.writer.write(frame)
        self._frames_written += 1
        return True

    def get_frames_written(self) -> int:
        """
        Get number of frames written so far.

        Returns:
            Number of frames written
        """
        return self._frames_written

    def close(self):
        """Release video writer resources."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with automatic cleanup."""
        self.close()

    def __del__(self):
        """Destructor to ensure resources are released."""
        self.close()

    def __repr__(self) -> str:
        """String representation of VideoWriter."""
        return (
            f"VideoWriter('{self.output_path}', "
            f"{self.frame_size[0]}x{self.frame_size[1]}, "
            f"{self.fps:.2f}fps, "
            f"codec='{self.codec}', "
            f"frames_written={self._frames_written})"
        )
