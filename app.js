// Sample rows matching data/sample_rehab_data.csv (hand-made sample, not real patient data): [knee angle, strain dB]
let dataset = [[168.5,34],[142,36.2],[118.4,39.5],[91.2,41],[166.8,35.1],[135.2,38.4],
  [88.6,42.1],[169,34.5],[114,48.5],[68.4,56.2],[165,37],[93.5,40.2]]
  .map(([angle, strain]) => ({ angle, strain }));

const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

const $ = (id) => document.getElementById(id);
const poseCanvas = $("poseCanvas"), pCtx = poseCanvas.getContext("2d");
const chartCanvas = $("chartCanvas"), cCtx = chartCanvas.getContext("2d");
const video = $("webcamVideo");

let idx, reps, shallowReps, alertsCount, targetReps, history, lowest, strained;
let autoTimer = null, stream = null, landmarker = null, smooth = null, lastSeen = 0, starting = false;
let audioCtx;
let kaggleRows = [];
let sessionMeta = null;
let dataSourceLabel = "Source: sample data";

function rehabRules() {
  return {
    mode: "rehab",
    bend: 140,
    straighten: 160,
    riskMin: 75,
    validMin: 80,
    validMax: 105,
    ideal: 90,
    slope: 0.65,
  };
}

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Detect bottom-of-rep knee angles for a single ordered angle sequence
function sequenceBottoms(angles) {
  if (!angles.length) return [];
  const sorted = [...angles].sort((a, b) => a - b);
  const pct = (p) => sorted[Math.floor(p * (sorted.length - 1))];
  const standing = pct(0.9), lowRef = pct(0.1);
  const range = Math.max(standing - lowRef, 1);
  const bend = standing - 0.35 * range;
  const straighten = standing - 0.10 * range;
  const bottoms = [];
  let low = null;
  for (const angle of angles) {
    if (angle < bend) low = low === null ? angle : Math.min(low, angle);
    else if (angle > straighten && low !== null) {
      bottoms.push(low);
      low = null;
    }
  }
  return bottoms;
}

// Video-level calibration: midpoint between correct and shallow median depths
function calibrateSquatForVideo(video) {
  const anglesFor = (rawLabel) => kaggleRows
    .filter((r) => r.video === video && r.rawLabel === rawLabel)
    .sort((a, b) => a.frame - b.frame)
    .map((r) => r.angle);
  const correctBottoms = sequenceBottoms(anglesFor(0));
  const shallowBottoms = sequenceBottoms(anglesFor(1));
  if (!correctBottoms.length || !shallowBottoms.length) return null;
  const correctMed = median(correctBottoms);
  const shallowMed = median(shallowBottoms);
  return { threshold: (correctMed + shallowMed) / 2, ideal: correctMed };
}

// Auto-calibrated squat profile for the Kaggle squat dataset (right_knee_angle)
function squatRules(angles, calibration) {
  const sorted = [...angles].sort((a, b) => a - b);
  const pct = (p) => sorted[Math.floor(p * (sorted.length - 1))];
  const standing = pct(0.9), lowRef = pct(0.1);
  const range = Math.max(standing - lowRef, 1);
  const validMax = calibration ? calibration.threshold : standing * 0.25;
  const ideal = calibration ? calibration.ideal : standing * 0.20;
  return {
    mode: "squat",
    standing,
    bend: standing - 0.35 * range,
    straighten: standing - 0.10 * range,
    riskMin: standing * 0.08,
    validMax,
    ideal,
  };
}

let rules = rehabRules();

const KAGGLE_LABEL_NAMES = {
  0: "Correct squat",
  1: "Shallow squat",
  2: "Forward lean",
  3: "Knees caving in",
  4: "Heels off ground",
  5: "Asymmetric squat",
};
const kaggleLabelCode = (raw) => (raw === 0 ? 0 : raw === 1 ? 10 : raw);

function setRules(next, idealText) {
  rules = next;
  $("idealText").textContent = idealText;
}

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

// One rep = bend below the start threshold, then straighten above the end threshold.
// Scored by its deepest angle (rehab profile) or normalised depth (squat profile).
function analyze(angle, strain = 0) {
  $("angleEl").textContent = `${angle.toFixed(1)}°`;
  if (strain > 52) strained = true;

  if (rules.mode === "rehab") {
    if (angle < rules.bend) {
      lowest = Math.min(lowest ?? 180, angle);
      if (angle < rules.riskMin) say(`Too deep (${lowest.toFixed(0)}°)! Come up slowly.`, true);
      else if (angle <= rules.validMax) say(`Good depth (${lowest.toFixed(0)}°). Now stand up above ${rules.straighten}°.`);
      else say(`Bend a little more — deepest so far ${lowest.toFixed(0)}°, target ${rules.validMin}°-${rules.validMax}°.`);
    } else if (angle > rules.straighten && lowest !== null) {
      finishRep();
    }
  } else {
    if (angle < rules.bend) {
      lowest = Math.min(lowest ?? 999, angle);
      if (angle < rules.riskMin) say(`Too deep (${lowest.toFixed(0)}°)! Come up slowly.`, true);
      else if (angle <= rules.validMax) say(`Good squat depth (${lowest.toFixed(0)}°). Now stand up.`);
      else say(`Bend a little deeper — deepest so far ${lowest.toFixed(0)}°, correct depth ≤ ${rules.validMax.toFixed(0)}°.`);
    } else if (angle > rules.straighten && lowest !== null) {
      finishRep();
    }
  }
}

function finishRep() {
  let accuracy, risk, valid;
  if (rules.mode === "rehab") {
    accuracy = Math.max(45, 100 - Math.abs(lowest - 90) * 0.65);
    risk = lowest < rules.riskMin || strained;
    valid = !risk && lowest >= rules.validMin && lowest <= rules.validMax;
  } else {
    risk = lowest < rules.riskMin;
    valid = !risk && lowest <= rules.validMax;
    accuracy = Math.max(45, 100 - 2 * Math.abs(lowest - rules.ideal));
  }
  history.push(accuracy);

  if (risk) {
    alertsCount++;
    targetReps = Math.max(5, targetReps - 1);
    $("adaptiveEl").textContent = "Plan: target reduced for safety";
    say(`Risk: ${strained ? "high strain" : rules.mode === "rehab" ? "knee bent too far" : "squat too deep"}. Rest, then go slower.`, true);
  } else if (valid) {
    reps++;
    say(`Correct rep! Deepest angle ${lowest.toFixed(0)}°.`);
  } else {
    shallowReps++;
    if (rules.mode === "squat") {
      say(`Shallow rep: deepest ${lowest.toFixed(0)}° (correct depth ≤ ${rules.validMax.toFixed(0)}°).`, true);
    } else {
      say(`Not counted: deepest angle was ${lowest.toFixed(0)}° (aim for 80° - 105°).`, true);
    }
  }

  lowest = null;
  strained = false;
  playTone(!valid);
  updateStats();
}

function updateStats() {
  const avg = history.length ? Math.round(history.reduce((a, b) => a + b, 0) / history.length) : null;
  $("repsEl").textContent = $("cValidEl").textContent = reps;
  $("shallowRepsEl").textContent = $("cShallowEl").textContent = shallowReps;
  $("targetRepsEl").textContent = targetReps;
  $("accEl").textContent = avg === null ? "--" : `${avg}%`;
  $("cTotalEl").textContent = history.length;
  $("cAlertsEl").textContent = alertsCount;
  $("clinicianNote").textContent = !history.length
    ? "No data yet. Start a session to see recommendations."
    : alertsCount >= 2 || avg < 75
      ? `Clinical alert: average accuracy ${avg}% with ${alertsCount} risk flag(s), ${reps} correct rep(s) and ${shallowReps} shallow rep(s). Consider lowering intensity and reviewing knee angle with the patient.`
      : `Stable performance: ${reps} correct rep(s), ${shallowReps} shallow rep(s), average accuracy ${avg}%, ${alertsCount} risk flag(s).`;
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

function drawLeg(points, angle, labels = null) {
  const warn = angle < rules.riskMin || (angle > rules.validMax && angle < rules.bend);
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
  if (labels) {
    pCtx.font = "12px system-ui";
    points.forEach((p, i) => {
      pCtx.fillStyle = "#e2e8f0";
      pCtx.fillText(labels[i] || "", p.x + 10, p.y - 8);
    });
  }
  const knee = points[points.length - 2];
  pCtx.fillStyle = "#f8fafc";
  pCtx.font = "bold 18px system-ui";
  pCtx.fillText(`${angle.toFixed(0)}°`, knee.x + 14, knee.y);
}

// Simulated 3-joint leg (hip -> knee -> ankle) for CSV / sample data
function drawSkeleton(angle) {
  const w = poseCanvas.width = poseCanvas.clientWidth || 440;
  poseCanvas.height = 270;
  const cx = w / 2;
  const hip = { x: cx - 15, y: 60 };
  const knee = { x: cx - 15, y: 145 };
  // Shin direction: straight down at 180°, rotates forward as the knee bends
  const shinAngle = (angle - 90) * Math.PI / 180;
  const ankle = { x: knee.x + Math.cos(shinAngle) * 92, y: knee.y + Math.sin(shinAngle) * 92 };
  drawLeg([hip, knee, ankle], angle, ["Hip", "Knee", "Ankle"]);
}

// Camera loop: detect the pose, pick the clearer leg, measure the knee
function cameraLoop() {
  if (!stream) return;
  if (video.readyState >= 2) {
    const w = poseCanvas.width = video.videoWidth;
    const h = poseCanvas.height = video.videoHeight;
    pCtx.drawImage(video, 0, 0, w, h);

    const result = landmarker.detectForVideo(video, performance.now());
    const pose = result.landmarks && result.landmarks[0];
    const seen = (ids) => pose ? Math.min(...ids.map((i) => pose[i].visibility)) : 0;
    const left = [23, 25, 27], right = [24, 26, 28]; // MediaPipe: hip, knee, ankle
    const leg = seen(left) >= seen(right) ? left : right;

    if (seen(leg) > 0.5) {
      const points = leg.map((i) => ({ x: pose[i].x * w, y: pose[i].y * h }));
      // Sanity check: hip must be above knee and knee above ankle in the image
      const ordered = points[0].y < points[1].y && points[1].y < points[2].y;
      if (!ordered) {
        smooth = null; // keep lowest so a brief glitch does not lose an open rep
        if (performance.now() - lastSeen > 1000) lowest = null;
        $("angleEl").textContent = "--";
        say("Pose looks wrong (joints out of order). Stand sideways, keep full body/leg in frame, move back 2-3 m and refresh.", true);
      } else {
        const raw = jointAngle(...points);
        smooth = smooth === null ? raw : smooth * 0.6 + raw * 0.4; // reduce jitter
        lastSeen = performance.now();
        drawLeg(points, smooth, ["Hip", "Knee", "Ankle"]);
        analyze(smooth);
      }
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
  $("sourceLabel").textContent = dataSourceLabel;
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
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
    video.srcObject = stream;
    await video.play();
    if (!$("consentCheck").checked) return stopCamera();
    sessionMeta = null;
    setRules(rehabRules(), "Ideal bottom of rep: 80° - 105°");
    resetSession();
    poseCanvas.style.height = "auto";
    $("camBtn").textContent = "Stop Camera";
    $("sourceLabel").textContent = "Source: live camera";
    say("Stand sideways 2-3 m from the camera with your full body (hip, knee, ankle) visible, then bend and straighten.");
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
  idx = reps = shallowReps = alertsCount = 0;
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

function resetKagglePanel(infoText = 'No Kaggle CSV loaded yet — use "Load CSV data"') {
  kaggleRows = [];
  $("videoSelect").innerHTML = '<option value="">—</option>';
  $("labelSelect").innerHTML = '<option value="">—</option>';
  $("videoSelect").disabled = true;
  $("labelSelect").disabled = true;
  $("loadSequenceBtn").disabled = true;
  $("kaggleInfo").textContent = infoText;
}

function fillKaggleSelectors() {
  const videos = [...new Set(kaggleRows.map((r) => r.video))].sort();
  const labels = [...new Set(kaggleRows.map((r) => r.rawLabel))].sort((a, b) => a - b);
  $("videoSelect").innerHTML = videos.map((v) => `<option value="${v}">${v}</option>`).join("");
  $("labelSelect").innerHTML = labels.map((l) => {
    const code = kaggleLabelCode(l);
    const name = KAGGLE_LABEL_NAMES[l] || `Label ${l}`;
    return `<option value="${l}">${name}${l === 0 || l === 1 ? ` — code ${code}` : ""}</option>`;
  }).join("");
  $("videoSelect").disabled = false;
  $("labelSelect").disabled = false;
  $("loadSequenceBtn").disabled = false;
}

function loadSelectedKaggleSequence() {
  if (!$("consentCheck").checked) return say("Please accept the consent option first.", true);
  if ($("loadSequenceBtn").disabled) return say('Load data/squat_features_augmented.csv first with "Load CSV data".', true);
  const video = $("videoSelect").value;
  const rawLabel = Number($("labelSelect").value);
  const seq = kaggleRows
    .filter((r) => r.video === video && r.rawLabel === rawLabel)
    .sort((a, b) => a.frame - b.frame);
  if (!seq.length) return say("No rows found for that video/form selection.", true);
  stopAuto();
  stopCamera();
  const angles = seq.map((r) => r.angle);
  const calibration = calibrateSquatForVideo(video);
  const profile = squatRules(angles, calibration);
  const depthText = calibration
    ? `correct ≤ ${profile.validMax.toFixed(0)}° · shallow > ${profile.validMax.toFixed(0)}°`
    : `correct ≤ ${profile.validMax.toFixed(0)}° (relative)`;
  setRules(profile, `Squat profile: ${depthText} · video-calibrated`);
  dataset = seq.map((r) => ({ angle: r.angle, strain: 0 }));
  sessionMeta = {
    video,
    labelName: KAGGLE_LABEL_NAMES[rawLabel] || `Label ${rawLabel}`,
    labelCode: kaggleLabelCode(rawLabel),
  };
  resetSession();
  dataSourceLabel = `Source: ${video} · ${sessionMeta.labelName} (${seq.length} frames)`;
  $("sourceLabel").textContent = dataSourceLabel;
  say(`Loaded ${seq.length} frames from ${video} (${sessionMeta.labelName}). Press "Auto Play" or "Next Reading".`);
}

async function loadCsvText(text, filename) {
  const [head, ...lines] = text.trim().split(/\r?\n/);
  const headers = head.toLowerCase().split(",").map((h) => h.trim());
  if (headers.includes("right_knee_angle") && headers.includes("label")) {
    const iVideo = headers.indexOf("video_file");
    const iFrame = headers.indexOf("frame");
    const iLabel = headers.indexOf("label");
    const iAngle = headers.indexOf("right_knee_angle");
    kaggleRows = lines.map((l) => l.split(","))
      .map((c) => ({
        video: (c[iVideo] || "").trim(),
        frame: parseFloat(c[iFrame]),
        rawLabel: parseInt(c[iLabel], 10),
        angle: parseFloat(c[iAngle]),
      }))
      .filter((r) => r.video && !isNaN(r.angle) && !isNaN(r.frame) && !isNaN(r.rawLabel));
    if (!kaggleRows.length) return say("The Kaggle CSV did not contain usable right_knee_angle rows.", true);
    stopAuto();
    stopCamera();
    fillKaggleSelectors();
    $("kaggleInfo").textContent = `${filename}: ${kaggleRows.length} rows, right_knee_angle`;
    $("kagglePanel").scrollIntoView({ behavior: "smooth", block: "center" });
    return say(`Detected Kaggle squat dataset (${kaggleRows.length} rows). Choose a Video and Form class above, then press "Use selected sequence".`);
  }

  let a = headers.findIndex((h) => h.includes("knee") && h.includes("angle"));
  if (a === -1) a = headers.findIndex((h) => h.includes("angle"));
  const s = headers.findIndex((h) => h.includes("strain") || h.includes("_db"));
  const parsed = lines.map((l) => l.split(","))
    .map((c) => ({ angle: parseFloat(c[a]), strain: parseFloat(c[s]) || 0 }))
    .filter((r) => !isNaN(r.angle));
  if (!parsed.length) return say("The CSV needs a joint angle column such as knee_angle_deg.", true);
  stopAuto();
  stopCamera();
  resetKagglePanel(`Loaded ${filename} (standard CSV). Load squat_features_augmented.csv for Kaggle Video/Form selection.`);
  sessionMeta = null;
  setRules(rehabRules(), "Ideal bottom of rep: 80° - 105°");
  dataset = parsed;
  resetSession();
  dataSourceLabel = `Source: ${filename} (${parsed.length} readings)`;
  $("sourceLabel").textContent = dataSourceLabel;
  say(`Loaded ${parsed.length} rows. Press "Auto Play".`);
}

$("csvInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  if (!$("consentCheck").checked) {
    e.target.value = "";
    return say("Please accept the consent option first.", true);
  }
  await loadCsvText(await file.text(), file.name);
  e.target.value = "";
});

$("loadSequenceBtn").addEventListener("click", loadSelectedKaggleSequence);

$("stepBtn").addEventListener("click", stepMotion);

$("autoBtn").addEventListener("click", () => {
  if (autoTimer) return stopAuto();
  if (stream || starting) return say("Stop the camera to replay data readings.", true);
  const delay = Math.min(1200, Math.max(50, Math.round(20000 / Math.max(dataset.length, 1))));
  autoTimer = setInterval(stepMotion, delay);
  $("autoBtn").textContent = "Stop Auto";
});

$("resetBtn").addEventListener("click", () => {
  stopAuto();
  resetSession();
  if (!stream) drawSkeleton(rules.mode === "squat" && dataset.length ? dataset[0].angle : 168);
  say("Session reset.");
});

$("escalateBtn").addEventListener("click", () => {
  $("escalateStatus").hidden = false;
  const sessionLine = sessionMeta
    ? `Session: ${sessionMeta.video} · ${sessionMeta.labelName} (label code ${sessionMeta.labelCode})\n`
    : "";
  const accList = history.map((v) => v.toFixed(1)).join(", ") || "-";
  const report = `OrthoLens Session Report\nDate: ${new Date().toLocaleString()}\n${sessionLine}Attempts: ${history.length}\nCorrect reps: ${reps}\nShallow reps: ${shallowReps}\nRisk alerts: ${alertsCount}\nAccuracy per rep (%): ${accList}\n\n${$("clinicianNote").textContent}\n`;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([report], { type: "text/plain" }));
  link.download = "ortholens_report.txt";
  link.click();
  $("escalateStatus").textContent = "Report downloaded. Share it with your physiotherapist.";
});

resetSession();
drawSkeleton(168);
