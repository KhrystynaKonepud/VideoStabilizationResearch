"""
Trajectory smoothing for video stabilization.

This module provides multiple methods for smoothing camera trajectory
to remove jitter while preserving intentional camera motion.
"""

import numpy as np
from typing import List, Literal
from scipy.ndimage import gaussian_filter1d
from filterpy.kalman import KalmanFilter


class MotionSmoother:
    """
    Smooth camera trajectory using various filtering methods.

    Supports three smoothing methods:
    1. Moving Average: Simple and fast, good for most cases
    2. Gaussian Filter: Smoother transitions than moving average
    3. Kalman Filter: Optimal estimation, best quality but slower

    Example:
        >>> smoother = MotionSmoother(method='moving_average', radius=30)
        >>> trajectory = [np.array([dx, dy, da]) for frame in frames]
        >>> smoothed = smoother.smooth(trajectory)
    """

    def __init__(
        self,
        method: Literal['moving_average', 'gaussian', 'kalman'] = 'moving_average',
        radius: int = 30,
        gaussian_sigma: float = 10.0,
        kalman_process_noise: float = 0.01,
        kalman_measurement_noise: float = 0.1
    ):
        """
        Initialize motion smoother.

        Args:
            method: Smoothing method to use
                - 'moving_average': Window-based averaging (fast)
                - 'gaussian': Gaussian filter (smooth)
                - 'kalman': Kalman filter (optimal)
            radius: Window size for moving average (frames)
            gaussian_sigma: Sigma for Gaussian filter
            kalman_process_noise: Process noise covariance for Kalman
            kalman_measurement_noise: Measurement noise covariance for Kalman
        """
        self.method = method
        self.radius = radius
        self.gaussian_sigma = gaussian_sigma
        self.kalman_process_noise = kalman_process_noise
        self.kalman_measurement_noise = kalman_measurement_noise

    def smooth(self, trajectory: List[np.ndarray]) -> List[np.ndarray]:
        """
        Smooth trajectory parameters.

        Args:
            trajectory: List of trajectory vectors, where each vector contains
                       transformation parameters (e.g., [dx, dy, angle])

        Returns:
            Smoothed trajectory as list of numpy arrays

        Example:
            >>> trajectory = [
            ...     np.array([1.0, 2.0, 0.1]),
            ...     np.array([1.2, 2.1, 0.12]),
            ...     np.array([0.8, 1.9, 0.09])
            ... ]
            >>> smoother = MotionSmoother(method='moving_average', radius=3)
            >>> smoothed = smoother.smooth(trajectory)
        """
        if not trajectory:
            return []

        # Convert to numpy array for efficient processing
        traj_array = np.array(trajectory)

        # Apply selected smoothing method
        if self.method == 'moving_average':
            smoothed_array = self._moving_average(traj_array)
        elif self.method == 'gaussian':
            smoothed_array = self._gaussian_smooth(traj_array)
        else:  # kalman
            smoothed_array = self._kalman_smooth(traj_array)

        # Convert back to list of arrays
        return [smoothed_array[i] for i in range(len(smoothed_array))]

    def _moving_average(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Apply moving average filter.

        This method computes the average of trajectory points within
        a sliding window of size 2*radius+1.

        Args:
            trajectory: Trajectory array of shape (N, D) where N is number
                       of frames and D is dimension of trajectory vector

        Returns:
            Smoothed trajectory array of shape (N, D)
        """
        n_frames = len(trajectory)
        smoothed = np.zeros_like(trajectory)

        for i in range(n_frames):
            # Define window boundaries
            start = max(0, i - self.radius)
            end = min(n_frames, i + self.radius + 1)

            # Compute mean over window
            smoothed[i] = np.mean(trajectory[start:end], axis=0)

        return smoothed

    def _gaussian_smooth(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian filter for smoothing.

        Uses scipy's gaussian_filter1d for efficient computation.
        Provides smoother transitions than moving average.

        Args:
            trajectory: Trajectory array of shape (N, D)

        Returns:
            Smoothed trajectory array of shape (N, D)
        """
        # When gaussian_sigma is 0 (default), derive it from smoothing_radius so
        # the radius slider has a real effect on Gaussian too.
        # Convention: radius ≈ 3σ  →  sigma = radius / 3.0
        sigma = self.gaussian_sigma if self.gaussian_sigma > 0 else max(1.0, self.radius / 3.0)
        smoothed = np.zeros_like(trajectory)

        # Apply Gaussian filter to each dimension independently
        for dim in range(trajectory.shape[1]):
            smoothed[:, dim] = gaussian_filter1d(
                trajectory[:, dim],
                sigma=sigma,
                mode='nearest'  # Handle boundaries
            )

        return smoothed

    def _kalman_smooth(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Apply RTS (Rauch-Tung-Striebel) smoother for optimal trajectory estimation.

        Runs a forward Kalman pass followed by a backward RTS pass, which uses
        all data (past AND future) to produce a true offline smoother.
        This is significantly better than a forward-only Kalman filter for
        pre-recorded video stabilization.

        State model:
            x[k] = F * x[k-1] + w    (process model)
            z[k] = H * x[k] + v      (measurement model)

        where:
            x = [position, velocity]
            F = [[1, 1], [0, 1]]  (constant velocity)
            H = [[1, 0]]           (measure position only)

        Args:
            trajectory: Trajectory array of shape (N, D)

        Returns:
            Smoothed trajectory array of shape (N, D)
        """
        n_frames, n_dims = trajectory.shape
        smoothed = np.zeros_like(trajectory)

        # Apply RTS smoother to each dimension independently
        for dim in range(n_dims):
            # Initialize Kalman filter
            kf = KalmanFilter(dim_x=2, dim_z=1)

            # State transition matrix (constant velocity model)
            kf.F = np.array([[1., 1.],  # position = position + velocity
                           [0., 1.]])    # velocity = velocity

            # Measurement function (measure position only)
            kf.H = np.array([[1., 0.]])

            # Initial state estimate
            kf.x = np.array([[trajectory[0, dim]], [0.]])

            # Covariance matrices
            kf.P *= 1000.  # Initial state covariance (uncertainty)
            kf.R = np.array([[self.kalman_measurement_noise]])
            kf.Q = np.eye(2) * self.kalman_process_noise  # Process noise

            # Forward pass — store all means and covariances
            means = np.zeros((n_frames, 2, 1))
            covariances = np.zeros((n_frames, 2, 2))
            for i in range(n_frames):
                kf.predict()
                kf.update(trajectory[i, dim])
                means[i] = kf.x.copy()
                covariances[i] = kf.P.copy()

            # RTS backward pass — uses all data for optimal smoothing
            means_s, _, _, _ = kf.rts_smoother(means, covariances)
            smoothed[:, dim] = means_s[:, 0, 0]

        return smoothed

    def compute_smoothness_metric(
        self,
        original: List[np.ndarray],
        smoothed: List[np.ndarray]
    ) -> float:
        """
        Compute trajectory smoothness metric.

        Measures how much jitter was removed by comparing the variance
        of frame-to-frame differences before and after smoothing.

        Args:
            original: Original trajectory
            smoothed: Smoothed trajectory

        Returns:
            Smoothness score in [0, 1] where higher is smoother

        Example:
            >>> original = [np.array([1, 2]), np.array([3, 1]), np.array([2, 3])]
            >>> smoothed = smoother.smooth(original)
            >>> score = smoother.compute_smoothness_metric(original, smoothed)
            >>> print(f"Smoothness improved by {score*100:.1f}%")
        """
        if len(original) < 2 or len(smoothed) < 2:
            return 0.0

        orig_array = np.array(original)
        smooth_array = np.array(smoothed)

        orig_diff = np.diff(orig_array, axis=0)    # (N-1, D)
        smooth_diff = np.diff(smooth_array, axis=0)

        # Per-axis variance reduction, then average.
        # Computing axis-by-axis prevents mixing dx/dy (pixels) with dθ (degrees)
        # into one variance, which would cause angle to be ignored numerically.
        reductions = []
        for dim in range(orig_diff.shape[1]):
            orig_var = float(np.var(orig_diff[:, dim]))
            if orig_var < 1e-12:
                continue
            smooth_var = float(np.var(smooth_diff[:, dim]))
            reductions.append(float(np.clip(1.0 - smooth_var / orig_var, 0.0, 1.0)))

        if not reductions:
            return 0.0

        return float(np.mean(reductions))

    def __repr__(self) -> str:
        """String representation of motion smoother."""
        if self.method == 'moving_average':
            params = f"radius={self.radius}"
        elif self.method == 'gaussian':
            params = f"sigma={self.gaussian_sigma}"
        else:
            params = f"process_noise={self.kalman_process_noise}"

        return f"MotionSmoother(method='{self.method}', {params})"
