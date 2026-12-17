// Sample rows matching data/sample_rehab_data.csv (hand-made sample, not real patient data): [knee angle, strain dB]
let dataset = [[168.5,34],[142,36.2],[118.4,39.5],[91.2,41],[166.8,35.1],[135.2,38.4],
  [88.6,42.1],[169,34.5],[114,48.5],[68.4,56.2],[165,37],[93.5,40.2]]
  .map(([angle, strain]) => ({ angle, strain }));

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

const $ = (id) => document.getElementById(id);
const poseCanvas = $("poseCanvas"), pCtx = poseCanvas.getContext("2d");
const chartCanvas = $("chartCanvas"), cCtx = chartCanvas.getContext("2d");
const video = $("webcamVideo");

let idx, reps, alertsCount, targetReps, history, lowest, strained;
let autoTimer = null, stream = null, landmarker = null, smooth = null, lastSeen = 0, starting = false;
let audioCtx;

function say(text, warn = false) {
  $("tipBox").textContent = text;
  $("tipBox").className = warn ? "alert warn" : "alert";
}

function playTone(warn) {
  try {
    audioCtx = audioCtx || new AudioContext();
    audioCtx.resume();
    const osc = audioCtx.createOscillator(), gain = audioCtx.createGain();
    osc.frequency.value = warn ? 330 : 580;
    gain.gain.value = 0.05;
    osc.connect(gain).connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.14);
  } catch (_) {}
}

// Angle at point b (the knee) formed by a-b-c, in degrees
function jointAngle(a, b, c) {
  let d = Math.abs(Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(a.y - b.y, a.x - b.x)) * 180 / Math.PI;
  return d > 180 ? 360 - d : d;
}

// One rep = bend below 140°, then straighten above 160°. It is scored by its deepest angle.
function analyze(angle, strain = 0) {
  $("angleEl").textContent = `${angle.toFixed(1)}°`;
  if (strain > 52) strained = true;

  if (angle < 140) {
    lowest = Math.min(lowest ?? 180, angle);
    if (angle < 75) say("Too deep! Come up slowly.", true);
    else if (angle <= 105) say("Good depth. Now stand up.");
    else say("Bend a little more, towards 90°.");
  } else if (angle > 160 && lowest !== null) {
    finishRep();
  }
}

function finishRep() {
  const accuracy = Math.max(45, Math.round(100 - Math.abs(lowest - 90) * 0.65));
  const risk = lowest < 75 || strained;
  const valid = !risk && lowest >= 80 && lowest <= 105;
  history.push(accuracy);

  if (risk) {
    alertsCount++;
    targetReps = Math.max(5, targetReps - 1);
    $("adaptiveEl").textContent = "Plan: target reduced for safety";
    say(`Risk: ${strained ? "high strain" : "knee bent too far"}. Rest, then go slower.`, true);
  } else if (valid) {
    reps++;
    say(`Valid rep! Deepest angle ${lowest.toFixed(0)}°.`);
  } else {
    say(`Not counted: deepest angle was ${lowest.toFixed(0)}° (aim for 80° - 105°).`, true);
  }

  lowest = null;
  strained = false;
  playTone(!valid);
  updateStats();
}

function updateStats() {
  const avg = history.length ? Math.round(history.reduce((a, b) => a + b, 0) / history.length) : null;
  $("repsEl").textContent = $("cValidEl").textContent = reps;
  $("targetRepsEl").textContent = targetReps;
  $("accEl").textContent = avg === null ? "--" : `${avg}%`;
  $("cTotalEl").textContent = history.length;
  $("cAlertsEl").textContent = alertsCount;
  $("clinicianNote").textContent = !history.length
    ? "No data yet. Start a session to see recommendations."
    : alertsCount >= 2 || avg < 75
      ? `Clinical alert: average accuracy ${avg}% with ${alertsCount} risk flag(s). Consider lowering intensity and reviewing knee angle with the patient.`
      : `Stable performance: ${reps} valid rep(s), average accuracy ${avg}%, ${alertsCount} risk flag(s).`;
  drawChart();
}

function drawChart() {
  const w = chartCanvas.width = chartCanvas.clientWidth || 700;
  const h = chartCanvas.height = 165;
  const x = (i) => history.length === 1 ? w / 2 : (i / (history.length - 1)) * (w - 70) + 50;
  const y = (v) => h - 20 - ((v - 40) / 60) * (h - 45);

  cCtx.font = "12px system-ui";
  cCtx.fillStyle = "#94a3b8";
  cCtx.strokeStyle = "rgba(148, 163, 184, 0.2)";
  cCtx.lineWidth = 1;
  [40, 60, 80, 100].forEach((v) => {
    cCtx.fillText(`${v}%`, 4, y(v) + 4);
    cCtx.beginPath();
    cCtx.moveTo(40, y(v));
    cCtx.lineTo(w, y(v));
    cCtx.stroke();
  });
  history.forEach((_, i) => cCtx.fillText(i + 1, x(i) - 3, h - 4));

  cCtx.strokeStyle = "#38bdf8";
  cCtx.lineWidth = 3;
  cCtx.beginPath();
  history.forEach((v, i) => cCtx.lineTo(x(i), y(v)));
  cCtx.stroke();
  history.forEach((v, i) => {
    cCtx.fillStyle = v >= 80 ? "#22c55e" : "#f59e0b";
    cCtx.beginPath();
    cCtx.arc(x(i), y(v), 5, 0, Math.PI * 2);
    cCtx.fill();
  });
}

function drawLeg(points, angle) {
  const warn = angle < 75 || (angle > 105 && angle < 140);
  pCtx.strokeStyle = warn ? "#f59e0b" : "#22c55e";
  pCtx.lineWidth = 5;
  pCtx.lineCap = "round";
  pCtx.beginPath();
  points.forEach((p) => pCtx.lineTo(p.x, p.y));
  pCtx.stroke();
  pCtx.fillStyle = "#38bdf8";
  points.forEach((p) => {
    pCtx.beginPath();
    pCtx.arc(p.x, p.y, 7, 0, Math.PI * 2);
    pCtx.fill();
  });
  const knee = points[points.length - 2];
  pCtx.fillStyle = "#f8fafc";
  pCtx.font = "bold 18px system-ui";
  pCtx.fillText(`${angle.toFixed(0)}°`, knee.x + 14, knee.y);
}

// Simulated skeleton for CSV / sample data
function drawSkeleton(angle) {
  const w = poseCanvas.width = poseCanvas.clientWidth || 440;
  poseCanvas.height = 270;
  const bend = Math.max(0, (170 - angle) * 0.55);
  const hip = { x: w / 2 - 25, y: 130 };
  drawLeg([{ x: w / 2 - 15, y: 55 }, hip,
    { x: hip.x + 28 + bend * 0.65, y: hip.y + 52 - bend * 0.25 },
    { x: hip.x + 8, y: 238 }], angle);
}

// Camera loop: detect the pose, pick the clearer leg, measure the knee
function cameraLoop() {
  if (!stream) return;
  if (video.readyState >= 2) {
    const w = poseCanvas.width = video.videoWidth;
    const h = poseCanvas.height = video.videoHeight;
    pCtx.drawImage(video, 0, 0, w, h);

    const pose = landmarker.detectForVideo(video, performance.now()).landmarks[0];
    const seen = (ids) => pose ? Math.min(...ids.map((i) => pose[i].visibility)) : 0;
    const left = [23, 25, 27], right = [24, 26, 28]; // hip, knee, ankle
    const leg = seen(left) >= seen(right) ? left : right;

    if (seen(leg) > 0.5) {
      const points = leg.map((i) => ({ x: pose[i].x * w, y: pose[i].y * h }));
      const raw = jointAngle(...points);
      smooth = smooth === null ? raw : smooth * 0.6 + raw * 0.4; // reduce jitter
      lastSeen = performance.now();
      drawLeg(points, smooth);
      analyze(smooth);
    } else if (performance.now() - lastSeen > 1000) {
      smooth = lowest = null; // leg lost: drop the unfinished rep
      $("angleEl").textContent = "--";
      const missing = ["hip", "knee", "ankle"].filter((_, i) => !pose || pose[leg[i]].visibility <= 0.5);
      say(`Not visible: ${missing.join(", ")}. Move back (2-3 m) and stand sideways.`, true);
    }
    // Mark the joints that are visible, even before the whole leg is
    if (pose && seen(leg) <= 0.5) {
      pCtx.fillStyle = "#f59e0b";
      leg.filter((i) => pose[i].visibility > 0.5).forEach((i) => {
        pCtx.beginPath();
        pCtx.arc(pose[i].x * w, pose[i].y * h, 9, 0, Math.PI * 2);
        pCtx.fill();
      });
    }
  }
  requestAnimationFrame(cameraLoop);
}

function stopAuto() {
  clearInterval(autoTimer);
  autoTimer = null;
  $("autoBtn").textContent = "Auto Play";
}

function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  smooth = lowest = null;
  $("camBtn").textContent = "Start Camera";
  $("sourceLabel").textContent = "Source: data readings";
  poseCanvas.style.height = "";
}

async function startCamera() {
  if (!$("consentCheck").checked) return say("Please accept the consent option first.", true);
  starting = true;
  stopAuto();
  say("Loading pose model and camera...");
  try {
    if (!landmarker) {
      const { PoseLandmarker, FilesetResolver } = await import(`${MP}/vision_bundle.mjs`);
      const files = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
      landmarker = await PoseLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: MODEL }, runningMode: "VIDEO", numPoses: 1,
      });
    }
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    await video.play();
    if (!$("consentCheck").checked) return stopCamera();
    resetSession();
    poseCanvas.style.height = "auto";
    $("camBtn").textContent = "Stop Camera";
    $("sourceLabel").textContent = "Source: live camera";
    say("Stand sideways, full leg visible, then bend your knee and straighten.");
    lastSeen = performance.now();
    cameraLoop();
  } catch (err) {
    console.error(err);
    stopCamera();
    say("Could not start the camera. Allow camera access, check your internet, and run via http://localhost.", true);
  } finally {
    starting = false;
  }
}

function stepMotion() {
  if (!$("consentCheck").checked) return say("Please accept the consent option first.", true);
  if (stream || starting) return say("Stop the camera to replay data readings.", true);
  if (idx >= dataset.length) {
    stopAuto();
    return say("End of data. Press Reset to replay.");
  }
  const { angle, strain } = dataset[idx++];
  drawSkeleton(angle);
  analyze(angle, strain);
}

function resetSession() {
  idx = reps = alertsCount = 0;
  targetReps = 8;
  history = [];
  lowest = smooth = null;
  strained = false;
  $("angleEl").textContent = "--";
  $("adaptiveEl").textContent = "Plan: normal";
  $("escalateStatus").hidden = true;
  updateStats();
}

document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
  const isPatient = btn.dataset.tab === "patient";
  $("patientView").hidden = !isPatient;
  $("clinicianView").hidden = isPatient;
  if (isPatient) drawChart();
}));

$("consentCheck").addEventListener("change", (e) => {
  $("privacyBadge").textContent = e.target.checked ? "Consent given" : "Processing stopped";
  if (!e.target.checked) { stopAuto(); stopCamera(); }
});

$("camBtn").addEventListener("click", () => {
  if (stream) { stopCamera(); say("Camera stopped."); }
  else if (!starting) startCamera();
});

$("csvInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  if (!$("consentCheck").checked) {
    e.target.value = "";
    return say("Please accept the consent option first.", true);
  }
  const [head, ...lines] = (await file.text()).trim().split(/\r?\n/);
  const headers = head.toLowerCase().split(",");
  let a = headers.findIndex((h) => h.includes("knee") && h.includes("angle"));
  if (a === -1) a = headers.findIndex((h) => h.includes("angle"));
  const s = headers.findIndex((h) => h.includes("strain") || h.includes("_db"));
  const parsed = lines.map((l) => l.split(","))
    .map((c) => ({ angle: parseFloat(c[a]), strain: parseFloat(c[s]) || 0 }))
    .filter((r) => !isNaN(r.angle));
  e.target.value = "";
  if (!parsed.length) return say("The CSV needs a joint angle column such as knee_angle_deg.", true);
  stopAuto();
  stopCamera();
  resetSession();
  dataset = parsed;
  $("sourceLabel").textContent = `Source: ${file.name} (${parsed.length} readings)`;
  say(`Loaded ${parsed.length} rows. Press "Auto Play".`);
});

$("stepBtn").addEventListener("click", stepMotion);

$("autoBtn").addEventListener("click", () => {
  if (autoTimer) return stopAuto();
  if (stream || starting) return say("Stop the camera to replay data readings.", true);
  autoTimer = setInterval(stepMotion, 1200);
  $("autoBtn").textContent = "Stop Auto";
});

$("resetBtn").addEventListener("click", () => {
  stopAuto();
  resetSession();
  if (!stream) drawSkeleton(168);
  say("Session reset.");
});

$("escalateBtn").addEventListener("click", () => {
  $("escalateStatus").hidden = false;
  const report = `OrthoLens Session Report\nDate: ${new Date().toLocaleString()}\nAttempts: ${history.length}\nValid reps: ${reps}\nRisk alerts: ${alertsCount}\nAccuracy per rep (%): ${history.join(", ") || "-"}\n\n${$("clinicianNote").textContent}\n`;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([report], { type: "text/plain" }));
  link.download = "ortholens_report.txt";
  link.click();
  $("escalateStatus").textContent = "Report downloaded. Share it with your physiotherapist.";
});

resetSession();
drawSkeleton(168);
