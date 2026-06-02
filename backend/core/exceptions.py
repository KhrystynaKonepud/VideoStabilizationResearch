"""
Custom exceptions for video stabilization.

This module defines custom exception classes for handling errors
during video stabilization processing.
"""


class VideoStabilizationError(Exception):
    """Base exception for all video stabilization errors."""
    pass


class VideoReadError(VideoStabilizationError):
    """Raised when unable to read video file."""
    pass


class VideoWriteError(VideoStabilizationError):
    """Raised when unable to write video file."""
    pass


class InsufficientFeaturesError(VideoStabilizationError):
    """Raised when insufficient features are detected or matched."""
    pass


class MotionEstimationError(VideoStabilizationError):
    """Raised when motion estimation fails."""
    pass


class ConfigurationError(VideoStabilizationError):
    """Raised when configuration parameters are invalid."""
    pass
