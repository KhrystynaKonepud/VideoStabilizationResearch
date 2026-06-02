/**
 * Main JavaScript for Video Stabilization Web Application
 */

// ===================================
// Global State
// ===================================
const state = {
    currentTaskId: null,
    selectedVideoId: null,
    pollInterval: null
};

// ===================================
// API Client
// ===================================
const API = {
    async fetchVideos() {
        const response = await fetch('/api/videos');
        return await response.json();
    },

    async fetchAlgorithms() {
        const response = await fetch('/api/algorithms');
        return await response.json();
    },

    async startStabilization(data) {
        const response = await fetch('/api/stabilize', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });
        return await response.json();
    },

    async getTaskStatus(taskId) {
        const response = await fetch(`/api/status/${taskId}`);
        return await response.json();
    },

    getDownloadUrl(taskId) {
        return `/api/download/${taskId}`;
    },

    getVideoUrl(videoPath) {
        return `/api/video/${videoPath}`;
    },

    async fetchSessionResults() {
        const response = await fetch('/api/session/results');
        return await response.json();
    },

    async fetchKeypoints(taskId) {
        const response = await fetch(`/api/keypoints/${taskId}`);
        return await response.json();
    }
};

// ===================================
// DOM Elements
// ===================================
const elements = {
    // Selectors
    videoSelect: document.getElementById('videoSelect'),
    algorithmSelect: document.getElementById('algorithmSelect'),
    videoInfo: document.getElementById('videoInfo'),

    // Parameters — ORB
    orbParams: document.getElementById('orbParams'),
    numFeatures: document.getElementById('numFeatures'),
    numFeaturesValue: document.getElementById('numFeaturesValue'),


    // Buttons
    startButton: document.getElementById('startButton'),
    downloadButton: document.getElementById('downloadButton'),
    keypointsButton: document.getElementById('keypointsButton'),

    // Keypoints
    keypointsSection: document.getElementById('keypointsSection'),

    // Sections
    initialState: document.getElementById('initialState'),
    progressSection: document.getElementById('progressSection'),
    resultsSection: document.getElementById('resultsSection'),

    // Progress
    progressBarFill: document.getElementById('progressBarFill'),
    progressText: document.getElementById('progressText'),
    processingInfo: document.getElementById('processingInfo'),

    // Results
    originalVideo: document.getElementById('originalVideo'),
    stabilizedVideo: document.getElementById('stabilizedVideo'),

    // Metrics — Performance
    metricTotalTime:    document.getElementById('metricTotalTime'),
    metricTimePerFrame: document.getElementById('metricTimePerFrame'),
    metricFPS:          document.getElementById('metricFPS'),
    metricFrames:       document.getElementById('metricFrames'),

    // Metrics — Motion Stability
    metricITF:        document.getElementById('metricITF'),
    metricSmoothness: document.getElementById('metricSmoothness'),
    metricSmoothnessBar: document.getElementById('metricSmoothnessBar'),
    metricVarDx:      document.getElementById('metricVarDx'),
    metricVarDxBar:   document.getElementById('metricVarDxBar'),
    metricVarDy:      document.getElementById('metricVarDy'),
    metricVarDyBar:   document.getElementById('metricVarDyBar'),
    metricVarDa:      document.getElementById('metricVarDa'),
    metricVarDaBar:   document.getElementById('metricVarDaBar'),
    // Metrics — Image Quality
    metricPSNR:       document.getElementById('metricPSNR'),
    metricPSNRMin:    document.getElementById('metricPSNRMin'),
    metricPSNRStd:    document.getElementById('metricPSNRStd'),
    metricSSIM:       document.getElementById('metricSSIM'),
    metricSSIMBar:    document.getElementById('metricSSIMBar'),
    metricSSIMMin:    document.getElementById('metricSSIMMin'),
    metricSSIMStd:    document.getElementById('metricSSIMStd'),
    // Metrics — Geometric
    metricCropRatio:    document.getElementById('metricCropRatio'),
    metricCropRatioBar: document.getElementById('metricCropRatioBar'),
    metricDistortion:   document.getElementById('metricDistortion'),
    // Metrics — Method Specific
    metricKeypoints: document.getElementById('metricKeypoints'),
    metricInlier:    document.getElementById('metricInlier')
};

// ===================================
// UI Functions
// ===================================
const UI = {
    showSection(section) {
        elements.initialState.classList.add('hidden');
        elements.progressSection.classList.add('hidden');
        elements.resultsSection.classList.add('hidden');

        section.classList.remove('hidden');
    },

    updateProgress(progress, text) {
        elements.progressBarFill.style.width = `${progress}%`;
        elements.progressText.textContent = text;
    },

    showError(message) {
        alert(`Помилка: ${message}`);
    },

    populateVideoSelect(videos) {
        elements.videoSelect.innerHTML = '<option value="">Оберіть відео...</option>';

        videos.forEach(video => {
            const option = document.createElement('option');
            option.value = video.id;
            option.textContent = `${video.filename} (${video.resolution}, ${video.duration}s)`;
            option.dataset.info = JSON.stringify(video);
            elements.videoSelect.appendChild(option);
        });
    },

    showVideoInfo(videoData) {
        elements.videoInfo.innerHTML = `
            <strong>Відео:</strong> ${videoData.filename}<br>
            <strong>Розмір:</strong> ${videoData.size_mb} MB<br>
            <strong>Тривалість:</strong> ${videoData.duration} секунд<br>
            <strong>FPS:</strong> ${videoData.fps}<br>
            <strong>Роздільність:</strong> ${videoData.resolution}<br>
            <strong>Кадрів:</strong> ${videoData.frame_count}
        `;
    },

    clearVideoInfo() {
        elements.videoInfo.innerHTML = '';
    },

    displayResults(taskData) {
        const result = taskData.result;

        // Set video sources
        elements.originalVideo.src = `/api/preview/${state.selectedVideoId}`;
        elements.stabilizedVideo.src = API.getVideoUrl(result.output_path);
        elements.originalVideo.load();
        elements.stabilizedVideo.load();

        // Performance metrics
        const t = result.processing_time;
        const n = result.num_frames_processed;
        elements.metricTotalTime.textContent = t ? t.toFixed(2) + ' с' : '—';
        elements.metricFrames.textContent = n ? n.toLocaleString() : '—';
        if (t && n) {
            elements.metricFPS.textContent = (n / t).toFixed(1) + ' fps';
            elements.metricTimePerFrame.textContent = (t / n * 1000).toFixed(1) + ' ms';
        }

        // Geometric — crop ratio
        if (result.crop_ratio !== undefined && result.crop_ratio !== null) {
            const cr = result.crop_ratio;
            elements.metricCropRatio.textContent = cr.toFixed(3);
            elements.metricCropRatioBar.style.width = (cr * 100).toFixed(1) + '%';
        }

        // Geometric — distortion score
        if (result.distortion_score !== undefined && result.distortion_score !== null) {
            elements.metricDistortion.textContent = result.distortion_score.toFixed(4);
        }

        // Method-specific — keypoints
        if (result.avg_features !== undefined) {
            elements.metricKeypoints.textContent = Math.round(result.avg_features).toLocaleString();
        }

        // Method-specific — inlier ratio
        if (result.avg_inlier_ratio !== undefined && result.avg_inlier_ratio !== null) {
            elements.metricInlier.textContent = result.avg_inlier_ratio.toFixed(1) + '%';
        }

        // Motion stability metrics
        if (result.quality_metrics && result.quality_metrics.motion_stability) {
            const ms = result.quality_metrics.motion_stability;

            elements.metricITF.textContent = ms.itf.toFixed(4);

            const pctDx = (ms.var_reduction_dx * 100).toFixed(1) + '%';
            elements.metricVarDx.textContent = pctDx;
            elements.metricVarDxBar.style.width = pctDx;

            const pctDy = (ms.var_reduction_dy * 100).toFixed(1) + '%';
            elements.metricVarDy.textContent = pctDy;
            elements.metricVarDyBar.style.width = pctDy;

            const pctDa = (ms.var_reduction_da * 100).toFixed(1) + '%';
            elements.metricVarDa.textContent = pctDa;
            elements.metricVarDaBar.style.width = pctDa;
        }

        // Image quality metrics
        if (result.quality_metrics && result.quality_metrics.image_quality) {
            const iq = result.quality_metrics.image_quality;
            const modeEl = document.getElementById('iqMode');
            if (modeEl) {
                modeEl.textContent = iq.comparison_mode === 'original_vs_stabilized'
                    ? 'оригінал vs стабілізоване'
                    : 'стабілізоване vs еталон';
            }

            // PSNR
            elements.metricPSNR.textContent = iq.psnr_mean.toFixed(2) + ' dB';

            elements.metricPSNRMin.textContent = iq.psnr_min.toFixed(2) + ' dB';
            elements.metricPSNRStd.textContent = '±' + iq.psnr_std.toFixed(2) + ' dB';

            // SSIM — bar scaled 0-100 %
            const ssimPct = (iq.ssim_mean * 100).toFixed(1) + '%';
            elements.metricSSIM.textContent = iq.ssim_mean.toFixed(4);
            elements.metricSSIMBar.style.width = ssimPct;
            elements.metricSSIMMin.textContent = iq.ssim_min.toFixed(4);
            elements.metricSSIMStd.textContent = '±' + iq.ssim_std.toFixed(4);
        }

        // Загальна плавність — з метрик стабільності руху
        if (result.quality_metrics && result.quality_metrics.motion_stability) {
            const ms = result.quality_metrics.motion_stability;
            const reductions = [ms.var_reduction_dx, ms.var_reduction_dy, ms.var_reduction_da]
                .filter(v => v !== undefined && v !== null);
            if (reductions.length > 0) {
                const avg = reductions.reduce((a, b) => a + b, 0) / reductions.length;
                const pct = (avg * 100).toFixed(1) + '%';
                elements.metricSmoothness.textContent = pct;
                elements.metricSmoothnessBar.style.width = pct;
            }
        }

        // Show results
        UI.showSection(elements.resultsSection);

        // Reset keypoints section, show button
        if (elements.keypointsSection) {
            elements.keypointsSection.classList.add('hidden');
            elements.keypointsSection.innerHTML = '';
        }
        if (elements.keypointsButton) {
            elements.keypointsButton.classList.remove('hidden');
            elements.keypointsButton.disabled = false;
            elements.keypointsButton.textContent = 'Детекція ключових точок';
        }
    },

    displayKeypoints(data) {
        const section = elements.keypointsSection;
        if (!section) return;

        const labelNames = { min: 'Мінімум', median: 'Медіана', max: 'Максимум' };

        section.innerHTML = `
            <div class="keypoints-header">
                <h3 class="section-title">Візуалізація ключових точок — ${data.algorithm}</h3>
                <p class="keypoints-meta">Досліджено ${data.sampled_frames} з ${data.total_frames} кадрів</p>
            </div>
            <div class="keypoints-grid">
                ${data.frames.map(f => `
                    <div class="keypoint-card">
                        <div class="keypoint-card-header">
                            <span class="keypoint-label">${labelNames[f.label] || f.label}</span>
                            <span class="keypoint-count">${f.keypoint_count.toLocaleString()} точок</span>
                        </div>
                        <img class="keypoint-image"
                             src="data:image/jpeg;base64,${f.image}"
                             alt="Кадр #${f.frame_index}"
                             loading="lazy">
                        <p class="keypoint-frame-info">Кадр #${f.frame_index}</p>
                    </div>
                `).join('')}
            </div>
        `;
    }
};

// ===================================
// Event Handlers
// ===================================
function handleVideoChange() {
    const selectedOption = elements.videoSelect.selectedOptions[0];

    if (selectedOption && selectedOption.value) {
        const videoData = JSON.parse(selectedOption.dataset.info);
        state.selectedVideoId = videoData.id;
        state.selectedVideoPath = videoData.path;
        UI.showVideoInfo(videoData);
    } else {
        state.selectedVideoId = null;
        state.selectedVideoPath = null;
        UI.clearVideoInfo();
    }
}

function handleParameterChange(input, valueDisplay) {
    valueDisplay.textContent = input.value;
}

function handleAlgorithmChange() {
    const algo = elements.algorithmSelect.value;
    // Only ORB has algorithm-specific params (num_features)
    elements.orbParams.classList.toggle('hidden', algo !== 'orb');
}

async function handleStartStabilization() {
    // Validate selection
    if (!state.selectedVideoId) {
        UI.showError('Будь ласка, оберіть відео');
        return;
    }

    // Get smoothing method
    const smoothingMethod = document.querySelector('input[name="smoothing"]:checked').value;

    // Collect parameters
    const algo = elements.algorithmSelect.value;
    const borderType = document.querySelector('input[name="border_type"]:checked').value;
    const cropPreset = document.querySelector('input[name="crop_preset"]:checked').value;
    const parameters = {
        border_type: borderType,
        crop_preset: cropPreset
    };
    if (algo !== 'akaze') {
        parameters.num_features = parseInt(elements.numFeatures.value);
    }

    // Prepare request data
    const requestData = {
        video_id: state.selectedVideoId,
        algorithm: elements.algorithmSelect.value,
        smoothing_method: smoothingMethod,
        parameters: parameters
    };

    // Disable button
    elements.startButton.disabled = true;
    elements.startButton.textContent = 'Запуск...';

    try {
        // Start stabilization
        const response = await API.startStabilization(requestData);

        if (response.error) {
            UI.showError(response.error);
            return;
        }

        state.currentTaskId = response.task_id;

        // Show progress section
        UI.showSection(elements.progressSection);
        UI.updateProgress(0, 'Ініціалізація...');

        // Start polling for status
        startStatusPolling();

    } catch (error) {
        UI.showError(error.message);
    } finally {
        elements.startButton.disabled = false;
        elements.startButton.textContent = 'Запустити стабілізацію';
    }
}

function startStatusPolling() {
    // Clear existing interval
    if (state.pollInterval) {
        clearInterval(state.pollInterval);
    }

    // Poll every 2 seconds
    state.pollInterval = setInterval(async () => {
        try {
            const status = await API.getTaskStatus(state.currentTaskId);

            if (status.status === 'processing') {
                UI.updateProgress(status.progress, 'Обробка відео...');

                if (status.progress > 0) {
                    elements.processingInfo.innerHTML = `
                        <strong>Відео ID:</strong> ${status.video_id}<br>
                        <strong>Алгоритм:</strong> ${status.algorithm}<br>
                        <strong>Метод:</strong> ${status.smoothing_method}
                    `;
                }
            } else if (status.status === 'completed') {
                // Stop polling
                clearInterval(state.pollInterval);
                state.pollInterval = null;

                // Show completion
                UI.updateProgress(100, 'Завершено!');

                // Display results
                setTimeout(() => {
                    UI.displayResults(status);
                    ComparisonTable.addRow(status);
                }, 500);

            } else if (status.status === 'failed') {
                // Stop polling
                clearInterval(state.pollInterval);
                state.pollInterval = null;

                UI.updateProgress(0, 'Помилка обробки');
                UI.showError(status.error || 'Невідома помилка');
                UI.showSection(elements.initialState);
            }

        } catch (error) {
            console.error('Error polling status:', error);
        }
    }, 2000);
}

function handleDownload() {
    if (state.currentTaskId) {
        const url = API.getDownloadUrl(state.currentTaskId);
        window.location.href = url;
    }
}

async function handleKeypointsVisualization() {
    if (!state.currentTaskId) return;

    const btn = elements.keypointsButton;
    const section = elements.keypointsSection;
    if (!btn || !section) return;

    btn.disabled = true;
    btn.textContent = 'Завантаження...';

    try {
        const data = await API.fetchKeypoints(state.currentTaskId);
        if (data.error) {
            UI.showError(data.error);
            return;
        }
        UI.displayKeypoints(data);
        section.classList.remove('hidden');
        section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (e) {
        UI.showError(e.message);
    } finally {
        btn.disabled = false;
        btn.textContent = 'Детекція ключових точок';
    }
}

// ===================================
// Comparison Table
// ===================================
const ComparisonTable = {
    _fmt(val, decimals = 2) {
        if (val === undefined || val === null || val === '—') return '—';
        if (typeof val === 'number') return val.toFixed(decimals);
        return val;
    },

    addRow(taskData) {
        const result = taskData.result;
        if (!result) return;

        const qm = result.quality_metrics || {};
        const ms = qm.motion_stability || {};
        const iq = qm.image_quality || {};

        const row = {
            video_id:         `#${taskData.video_id}`,
            algorithm:        (taskData.algorithm || '').toUpperCase(),
            num_features:     taskData.algorithm === 'orb' ? (taskData.parameters?.num_features ?? '—') : '—',
            smoothing:        taskData.smoothing_method || '—',
            crop_preset:      taskData.parameters?.crop_preset || '—',
            border_type:      taskData.parameters?.border_type || '—',
            itf:              ms.itf !== undefined ? this._fmt(ms.itf, 4) : '—',
            smoothness:       (() => {
                const reductions = [ms.var_reduction_dx, ms.var_reduction_dy, ms.var_reduction_da].filter(v => v !== undefined && v !== null);
                if (reductions.length === 0) return '—';
                const avg = reductions.reduce((a, b) => a + b, 0) / reductions.length;
                return (avg * 100).toFixed(1) + '%';
            })(),
            psnr:             iq.psnr_mean !== undefined ? this._fmt(iq.psnr_mean, 2) : '—',
            ssim:             iq.ssim_mean !== undefined ? this._fmt(iq.ssim_mean, 4) : '—',
            crop_ratio:       result.crop_ratio !== undefined ? this._fmt(result.crop_ratio, 3) : '—',
            distortion:       result.distortion_score !== undefined ? this._fmt(result.distortion_score, 4) : '—',
            inlier_ratio:     result.avg_inlier_ratio !== undefined ? result.avg_inlier_ratio.toFixed(1) + '%' : '—',
            avg_matches:      result.avg_features !== undefined ? Math.round(result.avg_features).toLocaleString() : '—',
            processing_time:  result.processing_time !== undefined ? result.processing_time.toFixed(1) : '—',
        };

        this._appendRow(row);

        const section = document.getElementById('comparisonSection');
        if (section) section.style.display = '';
    },

    _appendRow(row) {
        const tbody = document.getElementById('comparisonTableBody');
        if (!tbody) return;
        const tr = document.createElement('tr');
        const cells = [
            row.video_id, row.algorithm, row.num_features, row.smoothing,
            row.crop_preset, row.border_type, row.itf, row.smoothness,
            row.psnr, row.ssim, row.crop_ratio, row.distortion,
            row.inlier_ratio, row.avg_matches, row.processing_time,
        ];
        cells.forEach(val => {
            const td = document.createElement('td');
            td.textContent = val;
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    },

    exportCsv() {
        const table = document.getElementById('comparisonTable');
        if (!table) return;
        const rows = [];
        for (const row of table.rows) {
            rows.push(Array.from(row.cells).map(c => c.textContent).join(','));
        }
        const csv = rows.join('\n');
        navigator.clipboard.writeText(csv).then(() => {
            const btn = document.getElementById('exportCsvBtn');
            const orig = btn.textContent;
            btn.textContent = 'Скопійовано!';
            setTimeout(() => { btn.textContent = orig; }, 2000);
        });
    },

    clear() {
        const tbody = document.getElementById('comparisonTableBody');
        if (tbody) tbody.innerHTML = '';
        const section = document.getElementById('comparisonSection');
        if (section) section.style.display = 'none';
    },

    async loadFromSession() {
        try {
            const data = await API.fetchSessionResults();
            if (data.results && data.results.length > 0) {
                data.results.forEach(r => {
                    this._appendRow({
                        video_id:        r.video_id,
                        algorithm:       r.algorithm,
                        num_features:    r.num_features,
                        smoothing:       r.smoothing,
                        crop_preset:     r.crop_preset,
                        border_type:     r.border_type,
                        itf:             r.itf,
                        smoothness:      r.smoothness_pct !== '—' ? r.smoothness_pct + '%' : '—',
                        psnr:            r.psnr,
                        ssim:            r.ssim,
                        crop_ratio:      r.crop_ratio,
                        distortion:      r.distortion_score,
                        inlier_ratio:    r.inlier_ratio_pct !== '—' ? r.inlier_ratio_pct + '%' : '—',
                        avg_matches:     typeof r.avg_matches === 'number' ? r.avg_matches.toLocaleString() : r.avg_matches,
                        processing_time: r.processing_time_s,
                    });
                });
                const section = document.getElementById('comparisonSection');
                if (section) section.style.display = '';
            }
        } catch (_) {}
    }
};

// ===================================
// Initialization
// ===================================
async function init() {
    console.log('Initializing Video Stabilization App...');

    // Setup parameter change handlers
    elements.numFeatures.addEventListener('input', () => {
        handleParameterChange(elements.numFeatures, elements.numFeaturesValue);
    });
    // Algorithm switch
    elements.algorithmSelect.addEventListener('change', handleAlgorithmChange);

    // Setup video selection handler
    elements.videoSelect.addEventListener('change', handleVideoChange);

    // Setup button handlers
    elements.startButton.addEventListener('click', handleStartStabilization);
    elements.downloadButton.addEventListener('click', handleDownload);
    elements.keypointsButton?.addEventListener('click', handleKeypointsVisualization);

    // Comparison table buttons
    document.getElementById('exportCsvBtn')?.addEventListener('click', () => ComparisonTable.exportCsv());
    document.getElementById('clearTableBtn')?.addEventListener('click', () => ComparisonTable.clear());

    // Load results from current session (in case page was refreshed)
    await ComparisonTable.loadFromSession();

    // Load videos
    try {
        const data = await API.fetchVideos();

        if (data.error) {
            UI.showError(data.error);
            return;
        }

        UI.populateVideoSelect(data.videos);

        console.log(`Loaded ${data.videos.length} videos from dataset`);
        console.log('Dataset stats:', data.stats);

    } catch (error) {
        console.error('Error loading videos:', error);
        UI.showError('Не вдалося завантажити список відео. Перевірте, чи існує датасет DeepStab.');
    }
}

// ===================================
// Start Application
// ===================================
document.addEventListener('DOMContentLoaded', init);
