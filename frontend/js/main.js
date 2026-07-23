/**
 * Deepfake Detector — Image Detection JS
 * Handles: drag-and-drop upload, API call, verdict rendering, Grad-CAM display
 */

const API_BASE = 'http://localhost:8000';

// ── DOM References ────────────────────────────────────────────────────────────
const dropZone     = document.getElementById('dropZone');
const fileInput    = document.getElementById('fileInput');
const browseBtn    = document.getElementById('browseBtn');
const previewArea  = document.getElementById('previewArea');
const previewImg   = document.getElementById('previewImg');
const metaName     = document.getElementById('metaName');
const metaSize     = document.getElementById('metaSize');
const metaType     = document.getElementById('metaType');
const analyzeBtn   = document.getElementById('analyzeBtn');
const changeFileBtn= document.getElementById('changeFileBtn');
const scanProgress = document.getElementById('scanProgress');
const progressFill = document.getElementById('progressFill');
const resultSection= document.getElementById('resultSection');
const verdictCard  = document.getElementById('verdictCard');
const verdictEmoji = document.getElementById('verdictEmoji');
const verdictLabel = document.getElementById('verdictLabel');
const ringFill     = document.getElementById('ringFill');
const ringPercent  = document.getElementById('ringPercent');
const metaScore    = document.getElementById('metaScore');
const metaThreshold= document.getElementById('metaThreshold');
const metaModel    = document.getElementById('metaModel');
const timeBadge    = document.getElementById('timeBadge');
const errorBox     = document.getElementById('errorBox');
const errorMsg     = document.getElementById('errorMsg');
const gradcamSection   = document.getElementById('gradcamSection');
const gradcamOriginal  = document.getElementById('gradcamOriginal');
const gradcamHeatmap   = document.getElementById('gradcamHeatmap');
const gradcamOverlay   = document.getElementById('gradcamOverlay');
const toastContainer   = document.getElementById('toastContainer');

let selectedFile = null;

// ── Utility: Format file size ─────────────────────────────────────────────────
function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

// ── Utility: Toast notification ───────────────────────────────────────────────
function showToast(message, type = 'info') {
  const icons = { error: '❌', success: '✅', info: 'ℹ️', warn: '⚠️' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<span class="toast-icon">${icons[type]}</span><span>${message}</span>`;
  toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

// ── Upload: drag-and-drop events ──────────────────────────────────────────────
dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', (e) => {
  if (!dropZone.contains(e.relatedTarget)) {
    dropZone.classList.remove('drag-over');
  }
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

dropZone.addEventListener('click', (e) => {
  if (e.target !== browseBtn) fileInput.click();
});

dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

browseBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});

fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

changeFileBtn.addEventListener('click', () => {
  fileInput.click();
});

// ── Handle File Selection ─────────────────────────────────────────────────────
function handleFile(file) {
  const allowed = ['image/jpeg', 'image/png', 'image/webp'];
  if (!allowed.includes(file.type)) {
    showToast('Unsupported file type. Please use JPG, PNG, or WEBP.', 'error');
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showToast('File too large. Maximum size is 10 MB.', 'error');
    return;
  }

  selectedFile = file;
  resetResults();

  // show preview
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImg.src = ev.target.result;
    previewImg.alt = `Preview of ${file.name}`;
  };
  reader.readAsDataURL(file);

  // fill meta
  metaName.textContent = file.name.length > 22
    ? file.name.substring(0, 19) + '...'
    : file.name;
  metaSize.textContent = formatSize(file.size);
  metaType.textContent = file.type.split('/')[1].toUpperCase();

  // toggle UI
  dropZone.style.display = 'none';
  previewArea.classList.add('visible');
  analyzeBtn.disabled = false;

  showToast(`${file.name} selected. Ready to analyze.`, 'success');
}

// ── Reset results ─────────────────────────────────────────────────────────────
function resetResults() {
  resultSection.classList.remove('visible');
  errorBox.classList.remove('visible');
  gradcamSection.style.display = 'none';
  scanProgress.classList.remove('visible');
  progressFill.style.width = '0%';
  clearSteps();
}

// ── Analyze button ────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', () => {
  if (!selectedFile) return;
  startAnalysis();
});

// ── Scanning Animation ────────────────────────────────────────────────────────
const steps = ['step1', 'step2', 'step3', 'step4'];
let stepInterval = null;

function clearSteps() {
  steps.forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove('active', 'done');
  });
}

function animateSteps() {
  let current = 0;
  const targets = [15, 40, 70, 92]; // progress % per step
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
  }, 700);
}

function finishSteps() {
  clearInterval(stepInterval);
  steps.forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove('active');
    el.classList.add('done');
  });
  progressFill.style.width = '100%';
}

// ── Run Analysis ──────────────────────────────────────────────────────────────
async function startAnalysis() {
  if (!selectedFile) return;

  // UI: show scanning
  analyzeBtn.disabled = true;
  previewArea.classList.remove('visible');
  scanProgress.classList.add('visible');
  errorBox.classList.remove('visible');
  resultSection.classList.remove('visible');
  animateSteps();

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const response = await fetch(`${API_BASE}/predict/image`, {
      method: 'POST',
      body: formData,
    });

    finishSteps();

    if (!response.ok) {
      const err = await response.json().catch(() => ({ detail: 'Server error' }));
      throw new Error(err.detail || `HTTP ${response.status}`);
    }

    const data = await response.json();
    await sleep(400); // brief pause so user sees 100%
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

const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));

// ── Render Result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  const isFake = data.label === 'FAKE';
  const conf = Math.round(data.confidence);

  // Verdict card
  verdictCard.className = `verdict-card ${isFake ? 'fake' : 'real'}`;
  verdictEmoji.textContent = isFake ? '🚨' : '✅';
  verdictLabel.textContent = data.label;

  // confidence ring
  ringPercent.textContent = `${conf}%`;
  const circumference = 2 * Math.PI * 45; // ≈ 283
  const offset = circumference - (conf / 100) * circumference;
  // trigger after reflow
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      ringFill.style.strokeDashoffset = offset;
    });
  });

  // Meta
  metaScore.textContent = data.final_score.toFixed(4);
  metaModel.textContent = data.source || 'image_model';
  timeBadge.textContent = `⏱ ${data.processing_time_seconds}s`;

  // Show section
  resultSection.classList.add('visible');
  resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  showToast(
    `${isFake ? '🚨 FAKE' : '✅ REAL'} detected with ${conf}% confidence`,
    isFake ? 'error' : 'success'
  );

  // Grad-CAM (if images returned)
  if (data.gradcam_original || data.gradcam_heatmap || data.gradcam_overlay) {
    showGradCam(data);
  }
}

// ── Render Grad-CAM ───────────────────────────────────────────────────────────
function showGradCam(data) {
  if (data.gradcam_original) {
    gradcamOriginal.src = `data:image/png;base64,${data.gradcam_original}`;
  }
  if (data.gradcam_heatmap) {
    gradcamHeatmap.src = `data:image/png;base64,${data.gradcam_heatmap}`;
  }
  if (data.gradcam_overlay) {
    gradcamOverlay.src = `data:image/png;base64,${data.gradcam_overlay}`;
  }
  gradcamSection.style.display = 'block';
}

// ── Show Error ────────────────────────────────────────────────────────────────
function showError(msg) {
  errorMsg.textContent = msg;
  errorBox.classList.add('visible');
  errorBox.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  showToast('Analysis failed: ' + msg, 'error');
}
