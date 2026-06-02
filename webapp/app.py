"""
Flask web application for video stabilization.

This application provides a web interface for stabilizing videos
using different algorithms and comparing results.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask.json.provider import DefaultJSONProvider
from flask_cors import CORS
from pathlib import Path
import uuid
import threading
import time
from typing import Dict
import logging
import json
import csv
import base64
import atexit
from datetime import datetime
import numpy as np
import cv2

from backend import ORBStabilizer, ORBConfig
from backend.algorithms import (
    AKAZEStabilizer, AKAZEConfig,
    BRISKStabilizer, BRISKConfig,
    SIFTStabilizer, SIFTConfig,
)
from dataset.deepstab_loader import DeepStabDataset
from metrics import VideoStabilizationEvaluator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NumpyJSONProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# Project root is one level up from webapp/
PROJECT_ROOT = Path(__file__).parent.parent

# Initialize Flask app
app = Flask(__name__)
app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)
CORS(app)

# Configuration — use absolute paths so send_file resolves correctly
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['UPLOAD_FOLDER'] = PROJECT_ROOT / 'uploads'
app.config['OUTPUT_FOLDER'] = PROJECT_ROOT / 'outputs'
app.config['DATA_FOLDER'] = PROJECT_ROOT / 'data'

# Create necessary directories
app.config['UPLOAD_FOLDER'].mkdir(exist_ok=True)
app.config['OUTPUT_FOLDER'].mkdir(exist_ok=True)

# Initialize dataset loader
try:
    dataset = DeepStabDataset(app.config['DATA_FOLDER'] / 'DeepStab')
    logger.info(f"Loaded dataset: {dataset}")
except FileNotFoundError as e:
    logger.warning(f"DeepStab dataset not found: {e}")
    dataset = None

# Initialize quality evaluator
quality_evaluator = VideoStabilizationEvaluator()

# Store for background tasks
tasks: Dict[str, dict] = {}

# Session results — накопичуються в пам'яті, зберігаються при зупинці сервера
session_results = []
session_start = datetime.now()
SESSIONS_DIR = PROJECT_ROOT / 'outputs' / 'sessions'
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def save_session_to_csv():
    """Зберігає результати поточної сесії у CSV файл при зупинці сервера."""
    if not session_results:
        return
    filename = SESSIONS_DIR / f"session_{session_start.strftime('%Y-%m-%d_%H-%M-%S')}.csv"

    headers = [
        'Відео', 'Алгоритм', 'Features', 'Згладжування', 'Обрізка', 'Краї',
        'ITF', 'Плавність (%)', 'PSNR (dB)', 'SSIM',
        'Crop Ratio', 'Distortion Score', 'Inlier Ratio (%)', 'Avg Matches', 'Час (с)',
    ]

    def _fmt(row):
        """Форматує рядок для CSV з читабельними значеннями."""
        smoothness = row['smoothness_pct']
        inlier = row['inlier_ratio_pct']
        return [
            row['video_id'],
            row['algorithm'],
            row['num_features'],
            row['smoothing'],
            row['crop_preset'],
            row['border_type'],
            row['itf'],
            f"{smoothness}%" if smoothness != '—' else '—',
            row['psnr'],
            row['ssim'],
            row['crop_ratio'],
            row['distortion_score'],
            f"{inlier}%" if inlier != '—' else '—',
            row['avg_matches'],
            row['processing_time_s'],
        ]

    with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for row in session_results:
            writer.writerow(_fmt(row))
    logger.info(f"Session saved: {filename}")


atexit.register(save_session_to_csv)


def run_stabilization_task(task_id: str, input_path: Path, config, video_id: str = '', algorithm: str = 'ORB'):
    """
    Run stabilization in background thread.

    Args:
        task_id: Unique task identifier
        input_path: Path to input video
        config: ORBConfig or AKAZEConfig
        algorithm: Algorithm name string
    """
    try:
        logger.info(f"Task {task_id}: Starting stabilization")
        tasks[task_id]['status'] = 'processing'
        tasks[task_id]['progress'] = 0

        # Create stabilizer based on config type
        if isinstance(config, AKAZEConfig):
            stabilizer = AKAZEStabilizer(config)
        elif isinstance(config, BRISKConfig):
            stabilizer = BRISKStabilizer(config)
        elif isinstance(config, SIFTConfig):
            stabilizer = SIFTStabilizer(config)
        else:
            stabilizer = ORBStabilizer(config)

        # Define output path: video{id}_{algo}_{smoothing}_{short_uid}_stabilized.mp4
        short_id = task_id[:8]
        output_path = app.config['OUTPUT_FOLDER'] / (
            f"video{video_id}_{algorithm.upper()}_{config.smoothing_method}_{short_id}_stabilized.mp4"
        )

        # Run stabilization
        result = stabilizer.stabilize_video(input_path, output_path)

        # Update task status
        if result.success:
            # --- compute all metrics BEFORE marking task as completed ---
            # (prevents race condition: UI must not read result mid-computation)

            task_result = {
                'output_path': output_path.relative_to(PROJECT_ROOT).as_posix(),
                'num_frames_processed': result.num_frames_processed,
                'num_frames_failed': result.num_frames_failed,
                'avg_features': round(result.avg_features_detected, 2),
                'avg_inlier_ratio': round(result.avg_inlier_ratio * 100, 1) if result.avg_inlier_ratio is not None else None,
                'processing_time': round(result.processing_time, 2),
            }

            # All metrics in one call — motion stability from actual output video
            # (accurate, algorithm-agnostic), image quality vs ground truth if available
            ground_truth = None
            if dataset is not None:
                candidate = dataset.stable_dir / input_path.name
                if candidate.exists():
                    ground_truth = candidate
                    logger.info(f"Task {task_id}: Using ground truth: {candidate.name}")
                else:
                    logger.info(f"Task {task_id}: No ground truth, using original_vs_stabilized")

            try:
                crop_ratio = getattr(stabilizer, 'actual_crop_ratio', 1.0)
                task_result['crop_ratio'] = round(crop_ratio, 4)
                task_result['distortion_score'] = round(result.distortion_score, 4) if result.distortion_score is not None else None
                report = quality_evaluator.evaluate(
                    original_video=input_path,
                    stabilized_video=output_path,
                    ground_truth_video=ground_truth,
                    algorithm_name=f"{algorithm}+{config.smoothing_method}",
                    video_name=input_path.name,
                    crop_ratio=crop_ratio,
                )
                task_result['quality_metrics'] = report.to_dict()
            except Exception as e:
                logger.warning(f"Task {task_id}: Metrics failed: {e}")

            # Append to session results for comparison table
            qm = task_result.get('quality_metrics', {})
            ms = qm.get('motion_stability', {})
            iq = qm.get('image_quality', {})
            num_features = tasks[task_id]['parameters'].get('num_features', '—')
            session_row = {
                'video_id':          f"#{tasks[task_id].get('video_id', '?')}",
                'algorithm':         algorithm.upper(),
                'num_features':      num_features if algorithm.lower() == 'orb' else '—',
                'smoothing':         tasks[task_id].get('smoothing_method', ''),
                'crop_preset':       tasks[task_id]['parameters'].get('crop_preset', '—'),
                'border_type':       tasks[task_id]['parameters'].get('border_type', '—'),
                'itf':               round(ms.get('itf', 0), 4) if ms else '—',
                'smoothness_pct':    round(
                    (ms.get('var_reduction_dx', 0) + ms.get('var_reduction_dy', 0) + ms.get('var_reduction_da', 0)) / 3 * 100, 1
                ) if ms else '—',
                'psnr':              round(iq.get('psnr_mean', 0), 2) if iq else '—',
                'ssim':              round(iq.get('ssim_mean', 0), 4) if iq else '—',
                'crop_ratio':        task_result.get('crop_ratio', '—'),
                'distortion_score':  task_result.get('distortion_score', '—'),
                'inlier_ratio_pct':  task_result.get('avg_inlier_ratio', '—'),
                'avg_matches':       round(task_result.get('avg_features', 0)),
                'processing_time_s': task_result.get('processing_time', '—'),
            }
            session_results.append(session_row)

            # Only now expose the result to the UI
            tasks[task_id]['result'] = task_result
            tasks[task_id]['progress'] = 100
            tasks[task_id]['status'] = 'completed'

            logger.info(f"Task {task_id}: Completed successfully")
        else:
            tasks[task_id]['status'] = 'failed'
            tasks[task_id]['error'] = result.error_log
            logger.error(f"Task {task_id}: Failed - {result.error_log}")

    except Exception as e:
        tasks[task_id]['status'] = 'failed'
        tasks[task_id]['error'] = str(e)
        logger.error(f"Task {task_id}: Exception - {e}", exc_info=True)


@app.route('/')
def index():
    """Render main page."""
    return render_template('index.html')


@app.route('/api/videos', methods=['GET'])
def get_videos():
    """
    Get list of available videos from DeepStab dataset.

    Returns:
        JSON: List of video information
    """
    if dataset is None:
        return jsonify({'error': 'Dataset not found'}), 404

    try:
        videos = dataset.get_videos_list_for_web()
        stats = dataset.get_dataset_stats()

        return jsonify({
            'videos': videos,
            'stats': stats
        })
    except Exception as e:
        logger.error(f"Error getting videos: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/algorithms', methods=['GET'])
def get_algorithms():
    """
    Get list of available stabilization algorithms.

    Returns:
        JSON: List of algorithms with parameters
    """
    _smoothing_methods = [
        {'id': 'moving_average', 'name': 'Moving Average',   'description': 'Швидкий та ефективний'},
        {'id': 'gaussian',       'name': 'Gaussian Filter',  'description': 'Плавніші результати'},
        {'id': 'kalman',         'name': 'Kalman Filter',    'description': 'Найкраща якість'},
    ]
    _border_param = {
        'id': 'border_type', 'name': 'Обробка країв', 'type': 'select',
        'options': [
            {'value': 'black',     'label': 'Чорні краї',   'hint': 'Краї залишаються чорними'},
            {'value': 'reflect',   'label': 'Дзеркалення',  'hint': 'Краї заповнюються дзеркальним відображенням'},
            {'value': 'replicate', 'label': 'Копіювання',   'hint': 'Краї заповнюються повторенням крайнього пікселя'},
        ],
        'default': 'black',
    }
    _crop_param = {
        'id': 'crop_preset', 'name': 'Розмір обрізки', 'type': 'select',
        'note': 'Застосовується тільки при режимі "Чорні краї"',
        'options': [
            {'value': 'minimal', 'label': 'Мінімальна', 'hint': 'Найбільше поле зору'},
            {'value': 'medium',  'label': 'Середня',    'hint': 'Збалансований варіант'},
            {'value': 'maximum', 'label': 'Максимальна','hint': 'Найменше поле зору'},
        ],
        'default': 'medium',
    }

    algorithms = [
        {
            'id': 'orb',
            'name': 'ORB',
            'description': 'Oriented FAST and Rotated BRIEF — швидкий бінарний дескриптор',
            'smoothing_methods': _smoothing_methods,
            'parameters': [
                {
                    'id': 'num_features', 'name': 'Кількість Features', 'type': 'range',
                    'min': 500, 'max': 10000, 'default': 3000, 'step': 500,
                    'description': 'Більше features = краща точність, але повільніше',
                },
                _border_param, _crop_param,
            ]
        },
        {
            'id': 'akaze',
            'name': 'AKAZE',
            'description': 'Accelerated-KAZE — стійкий до змін освітлення, нелінійний масштабний простір',
            'smoothing_methods': _smoothing_methods,
            'parameters': [_border_param, _crop_param]
        },
        {
            'id': 'brisk',
            'name': 'BRISK',
            'description': 'Binary Robust Invariant Scalable Keypoints — багатомасштабний FAST з 512-бітним дескриптором',
            'smoothing_methods': _smoothing_methods,
            'parameters': [_border_param, _crop_param]
        },
        {
            'id': 'sift',
            'name': 'SIFT',
            'description': 'Scale-Invariant Feature Transform — 128-dim float дескриптор, стійкий до масштабу та повороту',
            'smoothing_methods': _smoothing_methods,
            'parameters': [_border_param, _crop_param]
        },
    ]

    return jsonify({'algorithms': algorithms})


@app.route('/api/stabilize', methods=['POST'])
def stabilize_video():
    """
    Start video stabilization task.

    Request JSON:
        - video_id: ID of video from dataset
        - algorithm: Algorithm to use ('orb')
        - smoothing_method: Smoothing method
        - parameters: Algorithm parameters

    Returns:
        JSON: Task ID and status
    """
    data = request.get_json()

    if not data:
        return jsonify({'error': 'No data provided'}), 400

    video_id = data.get('video_id')
    algorithm = data.get('algorithm', 'orb')
    smoothing_method = data.get('smoothing_method', 'moving_average')
    parameters = data.get('parameters', {})

    if not video_id:
        return jsonify({'error': 'No video_id provided'}), 400

    # Get video path from dataset
    if dataset is None:
        return jsonify({'error': 'Dataset not available'}), 404

    video_path = dataset.unstable_dir / f"{video_id}.avi"
    if not video_path.exists():
        return jsonify({'error': f'Video not found: {video_id}'}), 404

    # Create task ID
    task_id = str(uuid.uuid4())

    # Create configuration based on algorithm
    try:
        algo = algorithm.lower()
        border = parameters.get('border_type', 'black')
        crop   = parameters.get('crop_preset', 'medium')

        if algo == 'akaze':
            config = AKAZEConfig(
                smoothing_method=smoothing_method,
                border_type=border,
                crop_preset=crop,
                verbose=False
            )
        elif algo == 'brisk':
            config = BRISKConfig(
                smoothing_method=smoothing_method,
                border_type=border,
                crop_preset=crop,
                verbose=False
            )
        elif algo == 'sift':
            config = SIFTConfig(
                smoothing_method=smoothing_method,
                border_type=border,
                crop_preset=crop,
                verbose=False
            )
        else:
            config = ORBConfig(
                num_features=int(parameters.get('num_features', 3000)),
                smoothing_method=smoothing_method,
                border_type=border,
                crop_preset=crop,
                verbose=False
            )
    except Exception as e:
        return jsonify({'error': f'Invalid configuration: {e}'}), 400

    # Initialize task
    tasks[task_id] = {
        'id': task_id,
        'status': 'queued',
        'progress': 0,
        'video_id': video_id,
        'algorithm': algorithm,
        'smoothing_method': smoothing_method,
        'parameters': parameters,
        'created_at': time.time()
    }

    # Start background thread
    thread = threading.Thread(
        target=run_stabilization_task,
        args=(task_id, video_path, config, str(video_id), algorithm)
    )
    thread.daemon = True
    thread.start()

    logger.info(f"Started task {task_id} for video {video_id}")

    return jsonify({
        'task_id': task_id,
        'status': 'queued',
        'message': 'Stabilization task started'
    })


@app.route('/api/status/<task_id>', methods=['GET'])
def get_status(task_id: str):
    """
    Get status of stabilization task.

    Args:
        task_id: Task identifier

    Returns:
        JSON: Task status and progress
    """
    if task_id not in tasks:
        return jsonify({'error': 'Task not found'}), 404

    task = tasks[task_id]

    return jsonify({
        'task_id': task_id,
        'status': task['status'],
        'progress': task['progress'],
        'video_id': task.get('video_id'),
        'algorithm': task.get('algorithm'),
        'smoothing_method': task.get('smoothing_method'),
        'parameters': task.get('parameters', {}),
        'result': task.get('result'),
        'error': task.get('error')
    })


@app.route('/api/download/<task_id>', methods=['GET'])
def download_video(task_id: str):
    """
    Download stabilized video.

    Args:
        task_id: Task identifier

    Returns:
        Video file download
    """
    if task_id not in tasks:
        return jsonify({'error': 'Task not found'}), 404

    task = tasks[task_id]

    if task['status'] != 'completed':
        return jsonify({'error': 'Task not completed'}), 400

    output_path = PROJECT_ROOT / task['result']['output_path']
    if not output_path.exists():
        return jsonify({'error': 'Output file not found'}), 404

    return send_file(output_path, as_attachment=True)


@app.route('/api/preview/<int:video_id>', methods=['GET'])
def preview_video(video_id: int):
    """
    Serve original dataset video as browser-compatible H.264 MP4.
    Transcodes AVI to MP4 on first access and caches the result.
    """
    if dataset is None:
        return jsonify({'error': 'Dataset not available'}), 404

    input_path = dataset.unstable_dir / f"{video_id}.avi"
    if not input_path.exists():
        return jsonify({'error': 'Video not found'}), 404

    preview_dir = PROJECT_ROOT / 'outputs' / 'previews'
    preview_dir.mkdir(exist_ok=True)
    preview_path = preview_dir / f"preview_{video_id}.mp4"

    if not preview_path.exists():
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(str(preview_path), fourcc, fps, (w, h))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
        cap.release()
        out.release()

    return send_file(preview_path, mimetype='video/mp4')


@app.route('/api/video/<path:video_path>', methods=['GET'])
def serve_video(video_path: str):
    """
    Serve video file.

    Args:
        video_path: Relative path to video

    Returns:
        Video file
    """
    # Security: only allow serving from specific directories
    full_path = (PROJECT_ROOT / video_path).resolve()

    # Check if it's from data directory
    if full_path.is_relative_to(app.config['DATA_FOLDER']):
        mimetype = 'video/x-msvideo' if full_path.suffix == '.avi' else 'video/mp4'
        return send_file(full_path, mimetype=mimetype)

    # Check if it's from outputs directory
    if full_path.is_relative_to(app.config['OUTPUT_FOLDER']):
        return send_file(full_path, mimetype='video/mp4')

    return jsonify({'error': 'Access denied'}), 403


@app.route('/api/tasks', methods=['GET'])
def get_tasks():
    """
    Get list of all tasks.

    Returns:
        JSON: List of tasks
    """
    tasks_list = [
        {
            'task_id': task_id,
            'status': task['status'],
            'video_id': task.get('video_id'),
            'algorithm': task.get('algorithm'),
            'created_at': task.get('created_at')
        }
        for task_id, task in tasks.items()
    ]

    return jsonify({'tasks': tasks_list})


@app.route('/api/session/results', methods=['GET'])
def get_session_results():
    """Return all results accumulated in this session."""
    return jsonify({'results': session_results})


@app.route('/api/keypoints/<task_id>', methods=['GET'])
def get_keypoints_visualization(task_id: str):
    """
    Generate keypoint visualization for 3 representative frames:
    min / median / max keypoint count from the original video.
    """
    if task_id not in tasks:
        return jsonify({'error': 'Task not found'}), 404

    task = tasks[task_id]
    if task['status'] != 'completed':
        return jsonify({'error': 'Task not completed'}), 400

    if dataset is None:
        return jsonify({'error': 'Dataset not available'}), 404

    video_id = task['video_id']
    algo = task.get('algorithm', 'orb').lower()
    params = task.get('parameters', {})

    video_path = dataset.unstable_dir / f"{video_id}.avi"
    if not video_path.exists():
        return jsonify({'error': 'Video not found'}), 404

    # Create detector matching the one used during stabilization
    if algo == 'orb':
        detector = cv2.ORB_create(nfeatures=int(params.get('num_features', 3000)))
    elif algo == 'akaze':
        detector = cv2.AKAZE_create()
    elif algo == 'brisk':
        detector = cv2.BRISK_create()
    elif algo == 'sift':
        detector = cv2.SIFT_create()
    else:
        detector = cv2.ORB_create()

    # Pass 1: sample frames and count keypoints
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return jsonify({'error': 'Cannot read video'}), 500

    sample_step = max(1, total_frames // 40)
    kp_counts = []  # [(frame_idx, count)]

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            keypoints, _ = detector.detectAndCompute(gray, None)
            kp_counts.append((frame_idx, len(keypoints)))
        frame_idx += 1
    cap.release()

    if not kp_counts:
        return jsonify({'error': 'No frames sampled'}), 500

    kp_counts.sort(key=lambda x: x[1])
    n = len(kp_counts)

    selected = [
        ('min',    kp_counts[0]),
        ('median', kp_counts[n // 2]),
        ('max',    kp_counts[-1]),
    ]

    # Pass 2: draw keypoints on selected frames
    cap = cv2.VideoCapture(str(video_path))
    results = []
    for label, (idx, count) in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, _ = detector.detectAndCompute(gray, None)
        out = frame.copy()
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(out, (x, y), 2, (0, 230, 60), -1)
        _, buf = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode('utf-8')
        results.append({
            'label': label,
            'frame_index': idx,
            'keypoint_count': count,
            'image': img_b64,
        })
    cap.release()

    return jsonify({
        'algorithm': algo.upper(),
        'total_frames': total_frames,
        'sampled_frames': n,
        'frames': results,
    })


if __name__ == '__main__':
    print("=" * 60)
    print("Video Stabilization Web Application")
    print("=" * 60)
    print(f"Dataset: {dataset if dataset else 'Not found'}")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER'].absolute()}")
    print(f"Output folder: {app.config['OUTPUT_FOLDER'].absolute()}")
    print("=" * 60)
    print("\nStarting server at http://localhost:5000")
    print("Press Ctrl+C to stop\n")

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
