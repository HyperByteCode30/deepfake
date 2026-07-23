/**
 * Deepfake Detector — Video Detection JS
 * Handles: drag-drop upload, strategy selection, API call,
 *          verdict rendering, Chart.js frame timeline, stats
 */

const API_BASE = 'http://localhost:8000';

// ── DOM References ────────────────────────────────────────────────────────────
const dropZone      = document.getElementById('dropZone');
const videoInput    = document.getElementById('videoInput');
const browseBtn     = document.getElementById('browseBtn');
const videoPreview  = document.getElementById('videoPreview');
const previewArea   = document.getElementById('previewArea');
const metaName      = document.getElementById('metaName');
const metaSize      = document.getElementById('metaSize');
const metaType      = document.getElementById('metaType');
const analyzeBtn    = document.getElementById('analyzeBtn');
const changeFileBtn = document.getElementById('changeFileBtn');
const scanProgress  = document.getElementById('scanProgress');
const progressFill  = document.getElementById('progressFill');
const resultSection = document.getElementById('resultSection');
const verdictCard   = document.getElementById('verdictCard');
const verdictEmoji  = document.getElementById('verdictEmoji');
const verdictLabel  = document.getElementById('verdictLabel');
const ringFill      = document.getElementById('ringFill');
const ringPercent   = document.getElementById('ringPercent');
const metaScore     = document.getElementById('metaScore');
const metaStrategy  = document.getElementById('metaStrategy');
const metaFrames    = document.getElementById('metaFrames');
const timeBadge     = document.getElementById('timeBadge');
const errorBox      = document.getElementById('errorBox');
const errorMsg      = document.getElementById('errorMsg');
const toastContainer= document.getElementById('toastContainer');

// scores
const scoreImage  = document.getElementById('scoreImage');
const scoreVideo  = document.getElementById('scoreVideo');
const scoreFinal  = document.getElementById('scoreFinal');

// stats
const statFrames  = document.getElementById('statFrames');
const statFake    = document.getElementById('statFake');
const statReal    = document.getElementById('statReal');
const statPeak    = document.getElementById('statPeak');

let selectedFile = null;
let frameChart   = null;

// ── Utility: Format bytes ─────────────────────────────────────────────────────
function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

// ── Utility: Sleep ────────────────────────────────────────────────────────────
const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));

// ── Utility: Toast notification ───────────────────────────────────────────────
function showToast(message, type = 'info') {
  const icons = { error: '❌', success: '✅', info: 'ℹ️', warn: '⚠️' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span class="toast-icon">${icons[type]}</span><span>${message}</span>`;
  toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 4500);
}

// ── Selected Strategy ─────────────────────────────────────────────────────────
function getStrategy() {
  const checked = document.querySelector('input[name="strategy"]:checked');
  return checked ? checked.value : 'confidence';
}

// ── Drag-and-Drop ─────────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', (e) => {
  if (!dropZone.contains(e.relatedTarget)) dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

dropZone.addEventListener('click', (e) => {
  if (e.target !== browseBtn) videoInput.click();
});

dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    videoInput.click();
  }
});

browseBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  videoInput.click();
});

videoInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

changeFileBtn.addEventListener('click', () => videoInput.click());

// ── Handle File ───────────────────────────────────────────────────────────────
function handleFile(file) {
  const allowed = ['video/mp4', 'video/avi', 'video/quicktime'];
  if (!allowed.includes(file.type) && !file.name.endsWith('.mov')) {
    showToast('Unsupported format. Please use MP4, AVI, or MOV.', 'error');
    return;
  }
  if (file.size > 100 * 1024 * 1024) {
    showToast('File too large. Maximum size is 100 MB.', 'error');
    return;
  }

  selectedFile = file;
  resetResults();

  // Video preview
  const url = URL.createObjectURL(file);
  videoPreview.src = url;
  videoPreview.load();

  // Meta info
  metaName.textContent = file.name.length > 22
    ? file.name.substring(0, 19) + '...'
    : file.name;
  metaSize.textContent = formatSize(file.size);
  const ext = file.name.split('.').pop().toUpperCase();
  metaType.textContent = ext;

  // Toggle UI
  dropZone.style.display = 'none';
  previewArea.classList.add('visible');
  analyzeBtn.disabled = false;

  showToast(`${file.name} selected. Ready to analyze.`, 'success');
}

// ── Reset ─────────────────────────────────────────────────────────────────────
function resetResults() {
  resultSection.classList.remove('visible');
  errorBox.classList.remove('visible');
  scanProgress.classList.remove('visible');
  progressFill.style.width = '0%';
  clearSteps();
  if (frameChart) {
    frameChart.destroy();
    frameChart = null;
  }
}

// ── Analyze Button ────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', () => {
  if (!selectedFile) return;
  startAnalysis();
});

// ── Step Animation ────────────────────────────────────────────────────────────
const steps = ['step1', 'step2', 'step3', 'step4', 'step5'];
let stepInterval = null;

function clearSteps() {
  steps.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.remove('active', 'done');
  });
}

function animateSteps() {
  let current = 0;
  const targets = [10, 28, 52, 75, 92];
  clearSteps();

  stepInterval = setInterval(() => {
    if (current < steps.length) {
      if (current > 0) {
        document.getElementById(steps[current - 1]).classList.remove('active');
        document.getElementById(steps[current - 1]).classList.add('done');
      }
      document.getElementById(steps[current]).classList.add('active');
      progressFill.style.width = `${targets[current]}%`;
      current++;
    }
  }, 1200);
}

function finishSteps() {
  clearInterval(stepInterval);
  steps.forEach(id => {
    const el = document.getElementById(id);
    if (el) { el.classList.remove('active'); el.classList.add('done'); }
  });
  progressFill.style.width = '100%';
}

// ── Run Analysis ──────────────────────────────────────────────────────────────
async function startAnalysis() {
  if (!selectedFile) return;

  const strategy = getStrategy();
  analyzeBtn.disabled = true;
  previewArea.classList.remove('visible');
  scanProgress.classList.add('visible');
  errorBox.classList.remove('visible');
  resultSection.classList.remove('visible');
  animateSteps();

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const response = await fetch(`${API_BASE}/predict/video?strategy=${strategy}`, {
      method: 'POST',
      body: formData,
    });

    finishSteps();

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: 'Server error' }));
      throw new Error(err.detail || `HTTP ${response.status}`);
    }

    const data = await response.json();
    await sleep(500);
    renderResult(data);

  } catch (err) {
    finishSteps();
    await sleep(300);
    showError(err.message);
  } finally {
    scanProgress.classList.remove('visible');
    previewArea.classList.add('visible');
    analyzeBtn.disabled = false;
    clearSteps();
  }
}

// ── Render Result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  const isFake = data.label === 'FAKE';
  const conf   = Math.round(data.confidence);

  // Verdict card
  verdictCard.className = `verdict-card ${isFake ? 'fake' : 'real'}`;
  verdictEmoji.textContent = isFake ? '🚨' : '✅';
  verdictLabel.textContent = data.label;

  // Confidence ring
  ringPercent.textContent = `${conf}%`;
  const circumference = 2 * Math.PI * 45;
  const offset = circumference - (conf / 100) * circumference;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      ringFill.style.strokeDashoffset = offset;
    });
  });

  // Meta
  metaScore.textContent    = data.final_score.toFixed(4);
  metaStrategy.textContent = data.strategy_used || 'confidence';
  metaFrames.textContent   = data.frames_analyzed;
  timeBadge.textContent    = `⏱ ${data.processing_time_seconds}s`;

  // Score breakdown
  scoreImage.textContent = data.image_model_score.toFixed(4);
  scoreVideo.textContent = data.video_model_score.toFixed(4);
  scoreFinal.textContent = data.final_score.toFixed(4);

  // Stats
  const scores    = data.per_frame_scores || [];
  const fakeCount = scores.filter(s => s > 0.5).length;
  const realCount = scores.length - fakeCount;
  const peakScore = scores.length > 0 ? Math.max(...scores) : 0;

  statFrames.textContent = data.frames_analyzed;
  statFake.textContent   = fakeCount;
  statReal.textContent   = realCount;
  statPeak.textContent   = peakScore.toFixed(3);

  // Show section
  resultSection.classList.add('visible');

  // Render chart after section is visible
  requestAnimationFrame(() => {
    renderChart(scores);
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });

  showToast(
    `${isFake ? '🚨 FAKE' : '✅ REAL'} — ${conf}% confidence · ${data.frames_analyzed} frames analyzed`,
    isFake ? 'error' : 'success'
  );
}

// ── Chart.js Frame Timeline ───────────────────────────────────────────────────
function renderChart(scores) {
  if (frameChart) {
    frameChart.destroy();
    frameChart = null;
  }

  const canvas = document.getElementById('frameChart');
  if (!canvas) return;

  const labels = scores.map((_, i) => `F${i + 1}`);

  // Per-point colors
  const pointColors = scores.map(s =>
    s > 0.5
      ? 'rgba(239, 68, 68, 0.9)'
      : 'rgba(16, 185, 129, 0.9)'
  );

  // Gradient for area fill — split red/green at 0.5
  const ctx = canvas.getContext('2d');

  // Red fill above threshold
  const redGrad = ctx.createLinearGradient(0, 0, 0, canvas.offsetHeight || 260);
  redGrad.addColorStop(0,   'rgba(239, 68, 68, 0.4)');
  redGrad.addColorStop(0.5, 'rgba(239, 68, 68, 0.1)');
  redGrad.addColorStop(1,   'rgba(239, 68, 68, 0.0)');

  // Green fill below threshold
  const greenGrad = ctx.createLinearGradient(0, 0, 0, canvas.offsetHeight || 260);
  greenGrad.addColorStop(0,   'rgba(16, 185, 129, 0.0)');
  greenGrad.addColorStop(0.5, 'rgba(16, 185, 129, 0.1)');
  greenGrad.addColorStop(1,   'rgba(16, 185, 129, 0.35)');

  Chart.defaults.color = '#94a3b8';
  Chart.defaults.font.family = "'Inter', sans-serif";

  frameChart = new Chart(canvas, {
    type: 'line',
    data: {
      labels,
      datasets: [
        // Main score line
        {
          label: 'Fake Confidence',
          data: scores,
          borderColor: 'rgba(124, 58, 237, 0.9)',
          borderWidth: 2.5,
          pointBackgroundColor: pointColors,
          pointBorderColor: 'transparent',
          pointRadius: scores.length > 40 ? 3 : 5,
          pointHoverRadius: 7,
          tension: 0.4,
          fill: false,
          order: 1,
          z: 10,
        },
        // Fake zone (above 0.5)
        {
          label: 'Fake Zone',
          data: scores.map(s => Math.max(s, 0.5)),
          borderColor: 'transparent',
          backgroundColor: redGrad,
          fill: {
            target: { value: 0.5 },
            above: redGrad,
            below: 'transparent',
          },
          pointRadius: 0,
          tension: 0.4,
          order: 2,
        },
        // Real zone (below 0.5)
        {
          label: 'Real Zone',
          data: scores.map(s => Math.min(s, 0.5)),
          borderColor: 'transparent',
          backgroundColor: greenGrad,
          fill: {
            target: { value: 0.5 },
            above: 'transparent',
            below: greenGrad,
          },
          pointRadius: 0,
          tension: 0.4,
          order: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: {
        duration: 1000,
        easing: 'easeOutQuart',
      },
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(13, 13, 36, 0.95)',
          borderColor: 'rgba(124, 58, 237, 0.4)',
          borderWidth: 1,
          padding: 12,
          callbacks: {
            title: (items) => `Frame ${items[0].dataIndex + 1}`,
            label: (item) => {
              if (item.datasetIndex !== 0) return null;
              const val = item.parsed.y;
              const label = val > 0.5 ? '🚨 Likely FAKE' : '✅ Likely REAL';
              return ` ${label} · Score: ${val.toFixed(4)}`;
            },
          },
          filter: (item) => item.datasetIndex === 0,
        },
      },
      scales: {
        x: {
          grid: {
            color: 'rgba(255,255,255,0.04)',
            drawBorder: false,
          },
          ticks: {
            color: '#475569',
            maxTicksLimit: 20,
            font: { size: 11 },
          },
        },
        y: {
          min: 0,
          max: 1,
          grid: {
            color: 'rgba(255,255,255,0.05)',
            drawBorder: false,
          },
          ticks: {
            color: '#475569',
            font: { size: 11 },
            callback: (v) => v.toFixed(1),
          },
          afterDataLimits(scale) {
            scale.max = 1;
            scale.min = 0;
          },
        },
      },
    },
    plugins: [
      // draw threshold line at y=0.5
      {
        id: 'thresholdLine',
        afterDraw(chart) {
          const { ctx: c, chartArea, scales } = chart;
          const y = scales.y.getPixelForValue(0.5);
          c.save();
          c.setLineDash([6, 4]);
          c.strokeStyle = 'rgba(255, 255, 255, 0.25)';
          c.lineWidth = 1.5;
          c.beginPath();
          c.moveTo(chartArea.left, y);
          c.lineTo(chartArea.right, y);
          c.stroke();
          c.setLineDash([]);

          // label
          c.fillStyle = 'rgba(255,255,255,0.4)';
          c.font = '11px Inter, sans-serif';
          c.fillText('0.5 threshold', chartArea.left + 6, y - 6);
          c.restore();
        },
      },
    ],
  });
}

// ── Show Error ────────────────────────────────────────────────────────────────
function showError(msg) {
  errorMsg.textContent = msg;
  errorBox.classList.add('visible');
  errorBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  showToast('Analysis failed: ' + msg, 'error');
}
