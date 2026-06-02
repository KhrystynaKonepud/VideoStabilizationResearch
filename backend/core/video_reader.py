"""
Video reading utilities with context manager support.

This module provides a clean interface for reading video files
using OpenCV with automatic resource management.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Iterator, Tuple, Optional
from backend.core.exceptions import VideoReadError


class VideoReader:
    """
    Context manager for reading video files.

    This class wraps OpenCV's VideoCapture with a clean interface
    and automatic resource management.

    Example:
        >>> with VideoReader('video.mp4') as reader:
        ...     for frame in reader:
        ...         process_frame(frame)

    Attributes:
        video_path: Path to video file
        fps: Frames per second
        frame_count: Total number of frames
        width: Frame width in pixels
        height: Frame height in pixels
        frame_size: Tuple of (width, height)
    """

    def __init__(self, video_path: Path):
        """
        Initialize video reader.

        Args:
            video_path: Path to video file

        Raises:
            VideoReadError: If video file cannot be opened
        """
        self.video_path = Path(video_path)

        if not self.video_path.exists():
            raise VideoReadError(f"Video file not found: {video_path}")

        self.cap = cv2.VideoCapture(str(video_path))

        if not self.cap.isOpened():
            raise VideoReadError(f"Cannot open video file: {video_path}")

        # Read video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_size = (self.width, self.height)

        # Internal state
        self._current_frame = 0

    def __iter__(self) -> Iterator[np.ndarray]:
        """
        Iterate over video frames.

        Yields:
            Frame as numpy array (H, W, 3) in BGR format

        Example:
            >>> reader = VideoReader('video.mp4')
            >>> for frame in reader:
            ...     print(frame.shape)
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
        self._current_frame = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            self._current_frame += 1
            yield frame

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read single frame.

        Returns:
            Tuple of (success, frame) where:
            - success: True if frame was read successfully
            - frame: Frame as numpy array or None if failed

        Example:
            >>> reader = VideoReader('video.mp4')
            >>> success, frame = reader.read_frame()
            >>> if success:
            ...     process_frame(frame)
        """
        ret, frame = self.cap.read()
        if ret:
            self._current_frame += 1
        return ret, frame

    def seek(self, frame_number: int) -> bool:
        """
        Seek to specific frame.

        Args:
            frame_number: Frame index to seek to (0-based)

        Returns:
            True if seek was successful

        Example:
            >>> reader = VideoReader('video.mp4')
            >>> reader.seek(100)  # Go to frame 100
            >>> success, frame = reader.read_frame()
        """
        if 0 <= frame_number < self.frame_count:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            self._current_frame = frame_number
            return True
        return False

    def get_current_frame_number(self) -> int:
        """
        Get current frame number.

        Returns:
            Current frame index (0-based)
        """
        return self._current_frame

    def close(self):
        """Release video capture resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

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
        """String representation of VideoReader."""
        return (
            f"VideoReader('{self.video_path}', "
            f"{self.width}x{self.height}, "
            f"{self.fps:.2f}fps, "
            f"{self.frame_count} frames)"
        )
