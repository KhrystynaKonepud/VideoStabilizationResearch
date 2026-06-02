"""
Configuration classes for video stabilization algorithms.

This module provides configuration dataclasses for different
stabilization algorithms with type-safe parameter definitions.
"""

from dataclasses import dataclass
from typing import Literal
from backend.algorithms.base import StabilizationConfig


@dataclass
class ORBConfig(StabilizationConfig):
    """
    Configuration for ORB-based video stabilization.

    This configuration includes parameters for:
    - ORB feature detection
    - Feature matching
    - Motion estimation
    - Trajectory smoothing
    - Border handling
    - Performance optimization
    """

    # ORB Feature Detection Parameters
    num_features: int = 3000
    """Number of ORB features to detect per frame (default: 3000)"""

    scale_factor: float = 1.2
    """Pyramid decimation ratio (default: 1.2)"""

    num_levels: int = 8
    """Number of pyramid levels (default: 8)"""

    edge_threshold: int = 31
    """Size of border where features are not detected (default: 31)"""

    first_level: int = 0
    """Level of pyramid to put source image (default: 0)"""

    wta_k: int = 2
    """Number of points producing each element of BRIEF descriptor (default: 2)"""

    score_type: Literal['HARRIS', 'FAST'] = 'HARRIS'
    """Scoring method for keypoints (HARRIS or FAST, default: HARRIS)"""

    patch_size: int = 31
    """Size of patch used by oriented BRIEF descriptor (default: 31)"""

    fast_threshold: int = 20
    """Threshold for FAST corner detector (default: 20)"""

    # Feature Matching Parameters
    matcher_type: Literal['BF', 'FLANN'] = 'BF'
    """Feature matcher type (BF=Brute Force, FLANN=Fast Library for Approximate Nearest Neighbors)"""

    norm_type: Literal['HAMMING', 'HAMMING2'] = 'HAMMING'
    """Norm type for matching binary descriptors (default: HAMMING)"""

    cross_check: bool = True
    """Enable cross-check matching for better quality (default: True)"""

    match_ratio_threshold: float = 0.75
    """Lowe's ratio test threshold for filtering matches (default: 0.75)"""

    min_match_count: int = 10
    """Minimum number of matches required for valid transformation (default: 10)"""

    # Motion Estimation Parameters
    estimation_method: Literal['homography', 'affine', 'euclidean'] = 'affine'
    """
    Motion estimation method:
    - homography: Full perspective transformation (8 DOF)
    - affine: Affine transformation (6 DOF) - recommended
    - euclidean: Rigid transformation (3 DOF)
    """

    ransac_reproj_threshold: float = 3.0
    """RANSAC reprojection error threshold in pixels (default: 3.0)"""

    ransac_confidence: float = 0.995
    """RANSAC confidence level (default: 0.995 = 99.5%)"""

    max_iterations: int = 2000
    """Maximum RANSAC iterations (default: 2000)"""

    # Motion Smoothing Parameters
    smoothing_method: Literal['moving_average', 'gaussian', 'kalman'] = 'moving_average'
    """
    Trajectory smoothing method:
    - moving_average: Simple moving average (fast, good quality)
    - gaussian: Gaussian filter (smoother results)
    - kalman: Kalman filter (best quality, slower)
    """

    smoothing_radius: int = 30
    """Window size for smoothing in frames (default: 30).
    For moving_average: direct window size.
    For gaussian: sigma = radius / 3.0 (so radius≈3σ covers 99.7% of the bell curve)."""

    gaussian_sigma: float = 0.0
    """Sigma for Gaussian smoothing. When 0 (default), derived from smoothing_radius: sigma = radius / 3.0."""

    crop_preset: str = 'medium'
    """
    Crop aggressiveness preset:
    - 'minimal':  p75 percentile + 1.0x buffer (least cropping, most FOV, minor edge risk)
    - 'medium':   p90 percentile + 1.1x buffer (balanced — default)
    - 'maximum':  p97 percentile + 1.3x buffer (safest, no black borders, most cropping)
    """

    # Kalman Filter Parameters
    kalman_process_noise: float = 0.001
    """Kalman filter process noise covariance (default: 0.001 — lower = smoother)"""

    kalman_measurement_noise: float = 1.0
    """Kalman filter measurement noise covariance (default: 1.0 — higher = smoother)"""

    # Border Handling
    border_type: Literal['black', 'reflect', 'replicate'] = 'black'
    """
    How to fill empty areas at frame edges after stabilization warp:
    - 'black':     black fill + center crop (crop_preset controls how much to hide)
    - 'reflect':   mirror frame content at edges; no crop, full frame kept
    - 'replicate': repeat last edge pixel outward; no crop, full frame kept
    """

    # Performance Parameters
    resize_factor: float = 1.0
    """Resize factor for faster processing (1.0 = original size, 0.5 = half size)"""

    skip_frames: int = 0
    """Process every Nth frame (0 = process all frames)"""

    # Debugging and Visualization
    show_matches: bool = False
    """Display feature matches during processing (default: False)"""

    save_trajectory: bool = True
    """Save trajectory visualization plot (default: True)"""

    verbose: bool = False
    """Enable verbose logging (default: False)"""

    def __post_init__(self):
        """Validate configuration parameters after initialization."""
        if self.num_features < 100:
            raise ValueError("num_features must be at least 100")
        if self.min_match_count < 4:
            raise ValueError("min_match_count must be at least 4")
        if not 0 < self.crop_ratio <= 1.0:
            raise ValueError("crop_ratio must be in (0, 1]")
        if self.smoothing_radius < 1:
            raise ValueError("smoothing_radius must be at least 1")
        if self.crop_preset not in ('minimal', 'medium', 'maximum'):
            raise ValueError("crop_preset must be one of: 'minimal', 'medium', 'maximum'")
        if self.border_type not in ('black', 'reflect', 'replicate'):
            raise ValueError("border_type must be one of: 'black', 'reflect', 'replicate'")
        if not 0 < self.resize_factor <= 1.0:
            raise ValueError("resize_factor must be in (0, 1]")


@dataclass
class AKAZEConfig(StabilizationConfig):
    """
    Configuration for AKAZE-based video stabilization.

    AKAZE (Accelerated-KAZE) uses nonlinear scale space via Modified Local
    Difference Binary (MLDB) descriptors. It produces float or binary descriptors
    depending on descriptor_type, and is more robust to illumination changes than ORB.
    """

    # AKAZE Feature Detection Parameters
    descriptor_type: int = 5
    """
    Descriptor type:
    - cv2.AKAZE_DESCRIPTOR_KAZE      = 0  (float, 64-dim)
    - cv2.AKAZE_DESCRIPTOR_KAZE_UPRIGHT = 1  (float, 64-dim, no rotation)
    - cv2.AKAZE_DESCRIPTOR_MLDB      = 5  (binary, default)
    - cv2.AKAZE_DESCRIPTOR_MLDB_UPRIGHT = 4  (binary, no rotation)
    """

    descriptor_size: int = 0
    """Size of the descriptor in bits. 0 = full size (default)."""

    descriptor_channels: int = 3
    """Number of channels in the descriptor (1, 2 or 3, default: 3)."""

    threshold: float = 0.001
    """Detector response threshold to accept a keypoint (default: 0.001).
    Lower = more keypoints detected."""

    n_octaves: int = 4
    """Maximum octave evolution of the image (default: 4)."""

    n_octave_layers: int = 4
    """Default number of sublevels per scale level (default: 4)."""

    diffusivity: int = 1
    """
    Diffusivity type for nonlinear diffusion:
    - cv2.KAZE_DIFF_PM_G1  = 0
    - cv2.KAZE_DIFF_PM_G2  = 1  (default, Perona-Malik G2)
    - cv2.KAZE_DIFF_WEICKERT = 2
    - cv2.KAZE_DIFF_CHARBONNIER = 3
    """

    # Feature Matching Parameters
    matcher_type: Literal['BF', 'FLANN'] = 'BF'
    """Feature matcher type (BF=Brute Force, FLANN)."""

    cross_check: bool = True
    """Enable cross-check matching for better quality (default: True)."""

    match_ratio_threshold: float = 0.75
    """Lowe's ratio test threshold (default: 0.75). Used when cross_check=False."""

    min_match_count: int = 10
    """Minimum number of matches required for valid transformation (default: 10)."""

    # Motion Estimation Parameters
    estimation_method: Literal['homography', 'affine', 'euclidean'] = 'affine'
    """Motion estimation method (homography / affine / euclidean)."""

    ransac_reproj_threshold: float = 3.0
    """RANSAC reprojection error threshold in pixels (default: 3.0)."""

    ransac_confidence: float = 0.995
    """RANSAC confidence level (default: 0.995)."""

    max_iterations: int = 2000
    """Maximum RANSAC iterations (default: 2000)."""

    # Motion Smoothing Parameters
    smoothing_method: Literal['moving_average', 'gaussian', 'kalman'] = 'moving_average'
    """Trajectory smoothing method."""

    smoothing_radius: int = 30
    """Window size for smoothing in frames (default: 30)."""

    gaussian_sigma: float = 0.0
    """Sigma for Gaussian smoothing. 0 = derived from smoothing_radius."""

    crop_preset: str = 'medium'
    """Crop aggressiveness preset: 'minimal', 'medium', 'maximum'."""

    # Kalman Filter Parameters
    kalman_process_noise: float = 0.001
    """Kalman filter process noise covariance (default: 0.001)."""

    kalman_measurement_noise: float = 1.0
    """Kalman filter measurement noise covariance (default: 1.0)."""

    # Border Handling
    border_type: Literal['black', 'reflect', 'replicate'] = 'black'
    """How to fill empty areas after warp: 'black', 'reflect', 'replicate'."""

    # Performance Parameters
    resize_factor: float = 1.0
    """Resize factor for faster processing (1.0 = original size)."""

    skip_frames: int = 0
    """Process every Nth frame (0 = all frames)."""

    # Debugging
    show_matches: bool = False
    """Display feature matches during processing."""

    save_trajectory: bool = True
    """Save trajectory visualization plot."""

    verbose: bool = False
    """Enable verbose logging."""

    def __post_init__(self):
        """Validate configuration parameters after initialization."""
        if self.min_match_count < 4:
            raise ValueError("min_match_count must be at least 4")
        if not 0 < self.crop_ratio <= 1.0:
            raise ValueError("crop_ratio must be in (0, 1]")
        if self.smoothing_radius < 1:
            raise ValueError("smoothing_radius must be at least 1")
        if self.crop_preset not in ('minimal', 'medium', 'maximum'):
            raise ValueError("crop_preset must be one of: 'minimal', 'medium', 'maximum'")
        if self.border_type not in ('black', 'reflect', 'replicate'):
            raise ValueError("border_type must be one of: 'black', 'reflect', 'replicate'")
        if not 0 < self.resize_factor <= 1.0:
            raise ValueError("resize_factor must be in (0, 1]")
        if self.threshold <= 0:
            raise ValueError("threshold must be positive")


@dataclass
class BRISKConfig(StabilizationConfig):
    """
    Configuration for BRISK-based video stabilization.

    BRISK (Binary Robust Invariant Scalable Keypoints) uses a FAST-based
    multi-scale detector and a binary descriptor built from sampled grey-level
    comparisons around each keypoint. Produces binary descriptors → Hamming norm.

    Key differences from ORB/AKAZE:
    - Multi-scale FAST detection (not a pyramid like ORB)
    - Pattern-based binary descriptor (fixed 512-bit)
    - No orientation by default at coarser scales
    """

    # BRISK Detector Parameters
    thresh: int = 30
    """FAST/AGAST detection threshold (default: 30).
    Lower = more keypoints, higher = fewer but stronger keypoints."""

    octaves: int = 3
    """Number of octaves for multi-scale detection (default: 3).
    0 = single scale (no multi-scale)."""

    pattern_scale: float = 1.0
    """Scale applied to the sampling pattern (default: 1.0).
    Larger = larger neighbourhood, more robust but less repeatable."""

    # Feature Matching Parameters
    matcher_type: Literal['BF', 'FLANN'] = 'BF'
    """Feature matcher type (BF=Brute Force, FLANN with LSH)."""

    cross_check: bool = True
    """Enable cross-check matching (default: True)."""

    match_ratio_threshold: float = 0.75
    """Lowe's ratio test threshold (default: 0.75). Used when cross_check=False."""

    min_match_count: int = 10
    """Minimum number of matches required for valid transformation (default: 10)."""

    # Motion Estimation Parameters
    estimation_method: Literal['homography', 'affine', 'euclidean'] = 'affine'
    """Motion estimation method."""

    ransac_reproj_threshold: float = 3.0
    """RANSAC reprojection error threshold in pixels (default: 3.0)."""

    ransac_confidence: float = 0.995
    """RANSAC confidence level (default: 0.995)."""

    max_iterations: int = 2000
    """Maximum RANSAC iterations (default: 2000)."""

    # Motion Smoothing Parameters
    smoothing_method: Literal['moving_average', 'gaussian', 'kalman'] = 'moving_average'
    """Trajectory smoothing method."""

    smoothing_radius: int = 30
    """Window size for smoothing in frames (default: 30)."""

    gaussian_sigma: float = 0.0
    """Sigma for Gaussian smoothing. 0 = derived from smoothing_radius."""

    crop_preset: str = 'medium'
    """Crop aggressiveness preset: 'minimal', 'medium', 'maximum'."""

    # Kalman Filter Parameters
    kalman_process_noise: float = 0.001
    """Kalman filter process noise covariance (default: 0.001)."""

    kalman_measurement_noise: float = 1.0
    """Kalman filter measurement noise covariance (default: 1.0)."""

    # Border Handling
    border_type: Literal['black', 'reflect', 'replicate'] = 'black'
    """How to fill empty areas after warp: 'black', 'reflect', 'replicate'."""

    # Performance Parameters
    resize_factor: float = 1.0
    """Resize factor for faster processing (1.0 = original size)."""

    skip_frames: int = 0
    """Process every Nth frame (0 = all frames)."""

    # Debugging
    show_matches: bool = False
    verbose: bool = False
    save_trajectory: bool = True

    def __post_init__(self):
        """Validate configuration parameters after initialization."""
        if self.min_match_count < 4:
            raise ValueError("min_match_count must be at least 4")
        if not 0 < self.crop_ratio <= 1.0:
            raise ValueError("crop_ratio must be in (0, 1]")
        if self.smoothing_radius < 1:
            raise ValueError("smoothing_radius must be at least 1")
        if self.crop_preset not in ('minimal', 'medium', 'maximum'):
            raise ValueError("crop_preset must be one of: 'minimal', 'medium', 'maximum'")
        if self.border_type not in ('black', 'reflect', 'replicate'):
            raise ValueError("border_type must be one of: 'black', 'reflect', 'replicate'")
        if not 0 < self.resize_factor <= 1.0:
            raise ValueError("resize_factor must be in (0, 1]")
        if self.thresh < 0:
            raise ValueError("thresh must be non-negative")
        if self.octaves < 0:
            raise ValueError("octaves must be non-negative")


@dataclass
class SIFTConfig(StabilizationConfig):
    """
    Configuration for SIFT-based video stabilization.

    SIFT (Scale-Invariant Feature Transform) uses a Difference-of-Gaussians (DoG)
    detector and produces a 128-dimensional float descriptor based on gradient
    histograms. It is highly robust to scale, rotation, and illumination changes.

    Key differences from binary-descriptor methods (ORB/AKAZE/BRISK):
    - Float 128-dim descriptor → L2 norm (not Hamming)
    - FLANN uses KDTree index (not LSH)
    - Lowe's ratio test is the standard filtering approach
    - Generally more accurate but slower than binary methods
    """

    # SIFT Detector / Descriptor Parameters
    n_features: int = 0
    """Maximum number of features to retain (0 = unlimited, default: 0)."""

    n_octave_layers: int = 3
    """Number of layers per octave in DoG scale space (default: 3)."""

    contrast_threshold: float = 0.04
    """Threshold for filtering weak keypoints in low-contrast regions (default: 0.04).
    Lower = more keypoints."""

    edge_threshold: int = 10
    """Threshold to filter edge-like keypoints (default: 10).
    Higher = more keypoints accepted near edges."""

    sigma: float = 1.6
    """Sigma of Gaussian applied to the input image at octave 0 (default: 1.6)."""

    # Feature Matching Parameters
    matcher_type: Literal['BF', 'FLANN'] = 'FLANN'
    """Feature matcher type. FLANN with KDTree is recommended for float descriptors."""

    cross_check: bool = False
    """Cross-check for BFMatcher (default: False — use ratio test instead)."""

    match_ratio_threshold: float = 0.75
    """Lowe's ratio test threshold (default: 0.75)."""

    min_match_count: int = 10
    """Minimum number of matches required for valid transformation (default: 10)."""

    # Motion Estimation Parameters
    estimation_method: Literal['homography', 'affine', 'euclidean'] = 'affine'
    """Motion estimation method."""

    ransac_reproj_threshold: float = 3.0
    """RANSAC reprojection error threshold in pixels (default: 3.0)."""

    ransac_confidence: float = 0.995
    """RANSAC confidence level (default: 0.995)."""

    max_iterations: int = 2000
    """Maximum RANSAC iterations (default: 2000)."""

    # Motion Smoothing Parameters
    smoothing_method: Literal['moving_average', 'gaussian', 'kalman'] = 'moving_average'
    """Trajectory smoothing method."""

    smoothing_radius: int = 30
    """Window size for smoothing in frames (default: 30)."""

    gaussian_sigma: float = 0.0
    """Sigma for Gaussian smoothing. 0 = derived from smoothing_radius."""

    crop_preset: str = 'medium'
    """Crop aggressiveness preset: 'minimal', 'medium', 'maximum'."""

    # Kalman Filter Parameters
    kalman_process_noise: float = 0.001
    kalman_measurement_noise: float = 1.0

    # Border Handling
    border_type: Literal['black', 'reflect', 'replicate'] = 'black'

    # Performance Parameters
    resize_factor: float = 1.0
    skip_frames: int = 0

    # Debugging
    show_matches: bool = False
    verbose: bool = False
    save_trajectory: bool = True

    def __post_init__(self):
        if self.min_match_count < 4:
            raise ValueError("min_match_count must be at least 4")
        if not 0 < self.crop_ratio <= 1.0:
            raise ValueError("crop_ratio must be in (0, 1]")
        if self.smoothing_radius < 1:
            raise ValueError("smoothing_radius must be at least 1")
        if self.crop_preset not in ('minimal', 'medium', 'maximum'):
            raise ValueError("crop_preset must be one of: 'minimal', 'medium', 'maximum'")
        if self.border_type not in ('black', 'reflect', 'replicate'):
            raise ValueError("border_type must be one of: 'black', 'reflect', 'replicate'")
        if not 0 < self.resize_factor <= 1.0:
            raise ValueError("resize_factor must be in (0, 1]")
        if self.n_features < 0:
            raise ValueError("n_features must be non-negative")
        if self.contrast_threshold <= 0:
            raise ValueError("contrast_threshold must be positive")
