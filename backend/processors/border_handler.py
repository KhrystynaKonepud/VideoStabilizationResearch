"""
Border handling for stabilized video frames.

This module handles the black borders that appear after applying
geometric transformations during video stabilization.
"""

import cv2
import numpy as np
from typing import Literal, Tuple


class BorderHandler:
    """
    Handle borders in stabilized video frames.

    After applying geometric transformations, black borders may appear.
    This class provides several strategies to handle them:

    1. Crop: Remove borders by cropping (recommended for best quality)
    2. Replicate: Replicate border pixels
    3. Reflect: Reflect border pixels
    4. Black: Keep black borders

    Example:
        >>> handler = BorderHandler(border_type='crop', crop_ratio=0.9)
        >>> processed = handler.process(warped_frame)
    """

    def __init__(
        self,
        border_type: Literal['crop', 'replicate', 'reflect', 'black'] = 'crop',
        crop_ratio: float = 0.9
    ):
        """
        Initialize border handler.

        Args:
            border_type: Strategy for handling borders
                - 'crop': Crop frame to remove borders (recommended)
                - 'replicate': Replicate edge pixels
                - 'reflect': Reflect edge pixels
                - 'black': Keep black borders
            crop_ratio: Fraction of frame to keep when cropping (0-1)
                       0.9 means keep center 90% of frame
        """
        self.border_type = border_type
        self.crop_ratio = crop_ratio

        if not 0 < crop_ratio <= 1.0:
            raise ValueError(f"crop_ratio must be in (0, 1], got {crop_ratio}")

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Process frame to handle borders according to selected strategy.

        Args:
            frame: Input frame as numpy array (H, W, 3)

        Returns:
            Processed frame with borders handled

        Example:
            >>> handler = BorderHandler(border_type='crop', crop_ratio=0.9)
            >>> frame = np.zeros((480, 640, 3), dtype=np.uint8)
            >>> processed = handler.process(frame)
            >>> print(processed.shape)  # Smaller due to cropping
        """
        if self.border_type == 'crop':
            return self._crop_borders(frame)
        elif self.border_type == 'replicate':
            return frame  # Handled during warping with BORDER_REPLICATE
        elif self.border_type == 'reflect':
            return frame  # Handled during warping with BORDER_REFLECT
        else:  # black
            return frame  # Keep as-is

    def _crop_borders(self, frame: np.ndarray) -> np.ndarray:
        """
        Crop frame to remove black borders.

        Crops the center portion of the frame according to crop_ratio.
        This removes black borders but reduces the field of view.

        Args:
            frame: Input frame (H, W, 3)

        Returns:
            Cropped frame
        """
        h, w = frame.shape[:2]

        # Calculate crop dimensions
        new_w = int(w * self.crop_ratio)
        new_h = int(h * self.crop_ratio)

        # Calculate crop coordinates (center crop)
        start_x = (w - new_w) // 2
        start_y = (h - new_h) // 2
        end_x = start_x + new_w
        end_y = start_y + new_h

        # Crop frame
        cropped = frame[start_y:end_y, start_x:end_x]

        # Resize back to original size
        resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

        return resized

    def get_crop_box(self, frame_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """
        Get crop box coordinates for given frame size.

        Args:
            frame_size: Frame size as (width, height)

        Returns:
            Tuple of (x1, y1, x2, y2) crop coordinates

        Example:
            >>> handler = BorderHandler(border_type='crop', crop_ratio=0.9)
            >>> x1, y1, x2, y2 = handler.get_crop_box((640, 480))
            >>> print(f"Crop box: ({x1}, {y1}) to ({x2}, {y2})")
        """
        w, h = frame_size

        # Calculate crop dimensions
        new_w = int(w * self.crop_ratio)
        new_h = int(h * self.crop_ratio)

        # Calculate crop coordinates (center crop)
        start_x = (w - new_w) // 2
        start_y = (h - new_h) // 2
        end_x = start_x + new_w
        end_y = start_y + new_h

        return start_x, start_y, end_x, end_y

    def get_border_mode(self) -> int:
        """
        Get OpenCV border mode constant for warp functions.

        Returns:
            OpenCV border mode constant

        Example:
            >>> handler = BorderHandler(border_type='replicate')
            >>> mode = handler.get_border_mode()
            >>> warped = cv2.warpAffine(frame, transform, size, borderMode=mode)
        """
        if self.border_type == 'replicate':
            return cv2.BORDER_REPLICATE
        elif self.border_type == 'reflect':
            return cv2.BORDER_REFLECT
        else:  # crop or black
            return cv2.BORDER_CONSTANT

    def __repr__(self) -> str:
        """String representation of border handler."""
        if self.border_type == 'crop':
            return f"BorderHandler(type='crop', ratio={self.crop_ratio})"
        else:
            return f"BorderHandler(type='{self.border_type}')"
