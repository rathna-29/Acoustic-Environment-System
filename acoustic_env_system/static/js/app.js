/*
 app.js
 ------
 - Captures raw microphone PCM using the Web Audio API (no ffmpeg / audio
   format conversion needed — we just send float samples straight to Flask).
 - Buffers ~3 seconds of audio, sends it to /api/audio for classification.
 - Polls /api/history, /api/predict, /api/recommendations, /api/stats to
   keep the dashboard updated.
*/

const CHUNK_SECONDS = 3;

let audioContext, mediaStream, sourceNode, processorNode;
let buffer = [];
let monitoring = false;

const toggleBtn = document.getElementById("toggleMicBtn");
const statusBadge = document.getElementById("statusBadge");

toggleBtn.addEventListener("click", () => {
  if (!monitoring) startMonitoring();
  else stopMonitoring();
});

async function startMonitoring() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    alert("Microphone access is required for this demo: " + err.message);
    return;
  }

  audioContext = new (window.AudioContext || window.webkitAudioContext)();
  sourceNode = audioContext.createMediaStreamSource(mediaStream);

  // ScriptProcessorNode is deprecated but works everywhere without extra
  // setup (AudioWorklet requires a separate module file + more plumbing).
  processorNode = audioContext.createScriptProcessor(4096, 1, 1);
  sourceNode.connect(processorNode);
  processorNode.connect(audioContext.destination);

  buffer = [];
  processorNode.onaudioprocess = (e) => {
    const input = e.inputBuffer.getChannelData(0);
    buffer.push(new Float32Array(input));

    const totalSamples = buffer.reduce((sum, b) => sum + b.length, 0);
    if (totalSamples >= audioContext.sampleRate * CHUNK_SECONDS) {
      sendChunk(buffer, audioContext.sampleRate);
      buffer = [];
    }
  };

  monitoring = true;
  toggleBtn.textContent = "Stop Monitoring";
  toggleBtn.classList.remove("btn-primary");
  toggleBtn.classList.add("btn-danger");
  statusBadge.textContent = "Mic: On";
  statusBadge.classList.remove("bg-secondary");
  statusBadge.classList.add("bg-success");
}

function stopMonitoring() {
  if (processorNode) processorNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
  if (audioContext) audioContext.close();

  monitoring = false;
  toggleBtn.textContent = "Start Monitoring";
  toggleBtn.classList.remove("btn-danger");
  toggleBtn.classList.add("btn-primary");
  statusBadge.textContent = "Mic: Off";
  statusBadge.classList.remove("bg-success");
  statusBadge.classList.add("bg-secondary");
}

function mergeBuffers(chunks) {
  const total = chunks.reduce((sum, b) => sum + b.length, 0);
  const merged = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  return merged;
}

async function sendChunk(chunks, sampleRate) {
  const merged = mergeBuffers(chunks);
  try {
    const res = await fetch("/api/audio", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples: Array.from(merged), sampleRate }),
    });
    if (!res.ok) return;
    const result = await res.json();
    updateCurrentReading(result);
    refreshDashboard();
  } catch (err) {
    console.error("Failed to send audio chunk:", err);
  }
}

function updateCurrentReading(result) {
  document.getElementById("currentDb").textContent = result.noise_level_db;
  document.getElementById("currentCategory").textContent = result.sound_category;
  document.getElementById("currentConfidence").textContent =
    "confidence: " + Math.round(result.confidence * 100) + "%";
}

// ---------- Charts ----------

const historyCtx = document.getElementById("historyChart").getContext("2d");
const historyChart = new Chart(historyCtx, {
  type: "line",
  data: { labels: [], datasets: [{ label: "Noise Level (dB)", data: [], borderColor: "#2b6cb0", tension: 0.3, fill: false }] },
  options: { animation: false, scales: { y: { beginAtZero: true, suggestedMax: 100 } } },
});

const predictionCtx = document.getElementById("predictionChart").getContext("2d");
const predictionChart = new Chart(predictionCtx, {
  type: "bar",
  data: { labels: [], datasets: [{ label: "Predicted dB", data: [], backgroundColor: "#f6ad55" }] },
  options: { animation: false, scales: { y: { beginAtZero: true, suggestedMax: 100 } } },
});

const categoryCtx = document.getElementById("categoryChart").getContext("2d");
const categoryChart = new Chart(categoryCtx, {
  type: "doughnut",
  data: { labels: [], datasets: [{ data: [], backgroundColor: ["#4299e1","#f6ad55","#68d391","#fc8181","#b794f4","#f687b3","#63b3ed","#cbd5e0"] }] },
  options: { animation: false },
});

async function refreshDashboard() {
  const [history, preds, recs, stats] = await Promise.all([
    fetch("/api/history?limit=50").then((r) => r.json()),
    fetch("/api/predict?hours=6").then((r) => r.json()),
    fetch("/api/recommendations").then((r) => r.json()),
    fetch("/api/stats").then((r) => r.json()),
  ]);

  historyChart.data.labels = history.map((h) => new Date(h.timestamp + "Z").toLocaleTimeString());
  historyChart.data.datasets[0].data = history.map((h) => h.noise_level_db);
  historyChart.update();

  predictionChart.data.labels = preds.map((p) => p.target_time);
  predictionChart.data.datasets[0].data = preds.map((p) => p.predicted_db);
  predictionChart.update();

  const recList = document.getElementById("recommendationsList");
  recList.innerHTML = "";
  (recs.recommendations || []).forEach((r) => {
    const li = document.createElement("li");
    li.className = "list-group-item";
    li.textContent = r;
    recList.appendChild(li);
  });

  if (stats.count) {
    document.getElementById("avgDb").textContent = stats.avg_db;
    document.getElementById("readingCount").textContent = stats.count;
    const cats = Object.keys(stats.category_counts || {});
    categoryChart.data.labels = cats;
    categoryChart.data.datasets[0].data = cats.map((c) => stats.category_counts[c]);
    categoryChart.update();
  }
}

// initial + periodic dashboard refresh (in case chunks are still buffering)
refreshDashboard();
setInterval(refreshDashboard, 5000);
