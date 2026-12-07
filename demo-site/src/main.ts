import {
  FACE_OVAL_CONTOUR,
  HOLO_EYE_LEFT,
  HOLO_EYE_RIGHT,
  HOLO_LIPS_OUTER,
  HOLO_MESH_TRIANGLES,
  HOLO_NOSE_RIDGE,
  LM,
  OVERLAY_PRESETS,
  OnDeviceFaceTracker,
  ScanSession,
  WebGLOverlayRenderer,
  analyzeFacialSurface,
  analyzeFrame,
  estimateEarGeometry,
  recommendEyewearFit,
  recommendRespiratorFit,
  recommendSkiGoggleFit,
  recommendVrHeadsetFit,
  type LiveFaceAnalysis,
  type OverlayAssetSpec,
  type Point3D,
  type SurfaceAnalysisResult,
} from "../../src/index.js";

const OVERLAY_ASSETS: Record<string, { spec: OverlayAssetSpec; physicalWidthMm: number }> = {
  wayfarer: {
    physicalWidthMm: 140,
    spec: {
      id: "wayfarer_pro",
      imageUrl: "./overlays/wayfarer_pro.png",
      placement: OVERLAY_PRESETS.EYEWEAR,
    },
  },
  aviator: {
    physicalWidthMm: 138,
    spec: {
      id: "aviator_gold",
      imageUrl: "./overlays/aviator_gold.png",
      placement: OVERLAY_PRESETS.EYEWEAR,
    },
  },
  goggles: {
    physicalWidthMm: 168,
    spec: {
      id: "alpine_goggles",
      imageUrl: "./overlays/alpine_goggles.png",
      placement: OVERLAY_PRESETS.SKI_GOGGLES,
    },
  },
};

const video = document.getElementById("webcamVideo") as HTMLVideoElement;
const canvas2d = document.getElementById("overlay2d") as HTMLCanvasElement;
const canvasGl = document.getElementById("overlayGl") as HTMLCanvasElement;
const ctx2d = canvas2d.getContext("2d")!;
const glRenderer = new WebGLOverlayRenderer(canvasGl, { enableSmoothing: true });

const hudStatus = document.getElementById("hudStatus")!;
const hudScale = document.getElementById("hudScale")!;
const hudFps = document.getElementById("hudFps")!;
const hudGuidance = document.getElementById("hudGuidance")!;
const metricsGrid = document.getElementById("metricsGrid")!;
const earSurfaceGrid = document.getElementById("earSurfaceGrid")!;
const verticalsGrid = document.getElementById("verticalsGrid")!;
const sandboxControls = document.getElementById("sandboxControls")!;
const webcamControls = document.getElementById("webcamControls")!;
const sessionStatus = document.getElementById("sessionStatus")!;

const btnModeSandbox = document.getElementById("btnModeSandbox") as HTMLButtonElement;
const btnModeWebcam = document.getElementById("btnModeWebcam") as HTMLButtonElement;
const btnStopWebcam = document.getElementById("btnStopWebcam") as HTMLButtonElement;
const btnStartSession = document.getElementById("btnStartSession") as HTMLButtonElement;

const slYaw = document.getElementById("slYaw") as HTMLInputElement;
const slPitch = document.getElementById("slPitch") as HTMLInputElement;
const slRoll = document.getElementById("slRoll") as HTMLInputElement;
const slIpd = document.getElementById("slIpd") as HTMLInputElement;
const slFaceW = document.getElementById("slFaceW") as HTMLInputElement;
const slNoseW = document.getElementById("slNoseW") as HTMLInputElement;
const slBridgeH = document.getElementById("slBridgeH") as HTMLInputElement;
const chkBlink = document.getElementById("chkBlink") as HTMLInputElement;
const chkEars = document.getElementById("chkEars") as HTMLInputElement;

let mode: "sandbox" | "webcam" = "sandbox";
let activeOverlay: "wayfarer" | "aviator" | "goggles" | "mesh" = "wayfarer";
let stream: MediaStream | null = null;
let rafId = 0;
let lastFrameTs = performance.now();
let frameCounter = 0;
let latestSurface: SurfaceAnalysisResult | null = null;
const session = new ScanSession({ frontTargetFrames: 8, sideTargetFrames: 6 });

const tracker = new OnDeviceFaceTracker({
  wasmBaseUrl: "./wasm",
  modelAssetPath: "./models/face_landmarker.task",
});
let landmarkerPromise: ReturnType<OnDeviceFaceTracker["getVideoLandmarker"]> | null = null;

// Offscreen canvas for on-device hair/beard pixel sampling every 10 frames
const sampleCanvas = document.createElement("canvas");
const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });

function resizeCanvases(): { w: number; h: number } {
  const rect = canvas2d.parentElement!.getBoundingClientRect();
  const w = Math.max(320, Math.round(rect.width));
  const h = Math.max(240, Math.round(rect.height));
  if (canvas2d.width !== w || canvas2d.height !== h) {
    canvas2d.width = w;
    canvas2d.height = h;
    canvasGl.width = w;
    canvasGl.height = h;
  }
  return { w, h };
}

function buildSyntheticLandmarks(): Point3D[] {
  const yaw = (Number(slYaw.value) * Math.PI) / 180;
  const pitch = (Number(slPitch.value) * Math.PI) / 180;
  const roll = (Number(slRoll.value) * Math.PI) / 180;
  const ipdMm = Number(slIpd.value);
  const faceWMm = Number(slFaceW.value);
  const noseWMm = Number(slNoseW.value);
  const bridgeHMm = Number(slBridgeH.value);
  const blinking = chkBlink.checked;

  const pxPerMm = 2.6;
  const fw = 960;
  const fh = 720;

  const pts: Point3D[] = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({ x: 0.5, y: 0.5, z: 0 }));

  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  const cosR = Math.cos(roll), sinR = Math.sin(roll);

  const project = (mx: number, my: number, mz: number): Point3D => {
    // Yaw around Y
    const x1 = mx * cosY + mz * sinY;
    const z1 = -mx * sinY + mz * cosY;
    // Pitch around X
    const y2 = my * cosP - z1 * sinP;
    const z2 = my * sinP + z1 * cosP;
    // Roll around Z
    const x3 = x1 * cosR - y2 * sinR;
    const y3 = x1 * sinR + y2 * cosR;
    return {
      x: 0.5 + (x3 * pxPerMm) / fw,
      y: 0.48 + (y3 * pxPerMm) / fh,
      z: -(z2 * pxPerMm) / fw,
    };
  };

  const halfIpd = ipdMm / 2;
  const ir = 11.7 / 2;
  const irV = blinking ? ir * 0.35 : ir;

  pts[LM.LEFT_IRIS_CENTER] = project(-halfIpd, -12, 8);
  pts[LM.LEFT_IRIS_LEFT] = project(-halfIpd - ir, -12, 8);
  pts[LM.LEFT_IRIS_RIGHT] = project(-halfIpd + ir, -12, 8);
  pts[LM.LEFT_IRIS_TOP] = project(-halfIpd, -12 - irV, 8);
  pts[LM.LEFT_IRIS_BOTTOM] = project(-halfIpd, -12 + irV, 8);

  pts[LM.RIGHT_IRIS_CENTER] = project(halfIpd, -12, 8);
  pts[LM.RIGHT_IRIS_LEFT] = project(halfIpd - ir, -12, 8);
  pts[LM.RIGHT_IRIS_RIGHT] = project(halfIpd + ir, -12, 8);
  pts[LM.RIGHT_IRIS_TOP] = project(halfIpd, -12 - irV, 8);
  pts[LM.RIGHT_IRIS_BOTTOM] = project(halfIpd, -12 + irV, 8);

  pts[LM.LEFT_EYE_OUTER] = project(-halfIpd - 14, -12, 4);
  pts[LM.LEFT_EYE_INNER] = project(-halfIpd + 14, -12, 8);
  pts[LM.RIGHT_EYE_INNER] = project(halfIpd - 14, -12, 8);
  pts[LM.RIGHT_EYE_OUTER] = project(halfIpd + 14, -12, 4);

  pts[LM.FOREHEAD_TOP] = project(0, -86, 4);
  pts[LM.GLABELLA] = project(0, -24, 12);
  pts[LM.NASION_BRIDGE] = project(0, -12, 10 + bridgeHMm * 0.7);
  pts[LM.UPPER_BRIDGE] = project(0, -4, 10 + bridgeHMm);
  pts[LM.MID_BRIDGE] = project(0, 10, 14 + bridgeHMm * 0.8);
  pts[LM.NOSE_TIP] = project(0, 26, 30);
  pts[LM.SUBNASALE] = project(0, 34, 14);
  pts[LM.LEFT_ALARE] = project(-noseWMm / 2, 30, 10);
  pts[LM.RIGHT_ALARE] = project(noseWMm / 2, 30, 10);
  pts[LM.LEFT_NOSTRIL_RIM] = project(-noseWMm * 0.44, 32, 12);
  pts[LM.RIGHT_NOSTRIL_RIM] = project(noseWMm * 0.44, 32, 12);
  pts[LM.LEFT_BRIDGE_WALL] = project(-9, -6, 10);
  pts[LM.RIGHT_BRIDGE_WALL] = project(9, -6, 10);

  pts[LM.MOUTH_LEFT] = project(-26, 56, 8);
  pts[LM.MOUTH_RIGHT] = project(26, 56, 8);
  pts[LM.UPPER_LIP_TOP] = project(0, 48, 13);
  pts[LM.UPPER_LIP_CENTER] = project(0, 54, 13);
  pts[LM.LOWER_LIP_CENTER] = project(0, 58, 13);
  pts[LM.LOWER_LIP_BOTTOM] = project(0, 64, 12);
  pts[LM.MENTOLABIAL_DIP] = project(0, 78, 10);
  pts[LM.CHIN_PROMINENCE] = project(0, 88, 14);
  pts[LM.CHIN_BOTTOM] = project(0, 102, 4);

  const halfW = faceWMm / 2;
  pts[LM.FACE_LEFT_CHEEK] = project(-halfW, 6, -18);
  pts[LM.FACE_RIGHT_CHEEK] = project(halfW, 6, -18);
  pts[LM.TEMPLE_LEFT] = project(-halfW * 0.96, -24, -18);
  pts[LM.TEMPLE_RIGHT] = project(halfW * 0.96, -24, -18);
  pts[LM.JAW_LEFT] = project(-halfW * 0.78, 64, -14);
  pts[LM.JAW_RIGHT] = project(halfW * 0.78, 64, -14);

  // Fill face oval smoothly for wireframe visualization
  const ovalCount = FACE_OVAL_CONTOUR.length;
  for (let i = 0; i < ovalCount; i++) {
    const idx = FACE_OVAL_CONTOUR[i];
    if (pts[idx].x === 0.5 && pts[idx].y === 0.5) {
      const a = (i / ovalCount) * Math.PI * 2 - Math.PI / 2;
      const rx = halfW * Math.cos(a);
      const ry = (a < 0 ? 86 : 102) * Math.sin(a);
      const rz = -18 * Math.abs(Math.cos(a)) + 4;
      pts[idx] = project(rx, ry, rz);
    }
  }

  // Fill remaining holo mesh vertices smoothly around nose/eyes/lips
  for (const idx of [...HOLO_EYE_LEFT, ...HOLO_EYE_RIGHT, ...HOLO_LIPS_OUTER, ...HOLO_NOSE_RIDGE]) {
    if (pts[idx].x === 0.5 && pts[idx].y === 0.5) {
      pts[idx] = project(0, 0, 10);
    }
  }
  return pts;
}

function draw2DOverlays(analysis: LiveFaceAnalysis, w: number, h: number) {
  ctx2d.clearRect(0, 0, w, h);

  const fw = analysis.frameWidth;
  const fh = analysis.frameHeight;
  const coverScale = Math.max(w / fw, h / fh);
  const ox = (w - fw * coverScale) / 2;
  const oy = (h - fh * coverScale) / 2;
  const toScreen = (p: Point3D) => ({
    x: p.x * fw * coverScale + ox,
    y: p.y * fh * coverScale + oy,
  });

  const lm = analysis.landmarks;

  // Draw face oval & subtle cyan wireframe in sandbox or mesh mode
  if (mode === "sandbox" || activeOverlay === "mesh") {
    ctx2d.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx2d.lineWidth = 1.4;
    ctx2d.beginPath();
    FACE_OVAL_CONTOUR.forEach((idx, i) => {
      const p = toScreen(lm[idx]);
      if (i === 0) ctx2d.moveTo(p.x, p.y);
      else ctx2d.lineTo(p.x, p.y);
    });
    ctx2d.closePath();
    ctx2d.stroke();

    // Eyes, irises & nose bridge
    ctx2d.fillStyle = "#34d399";
    for (const idx of [LM.LEFT_IRIS_CENTER, LM.RIGHT_IRIS_CENTER, LM.NASION_BRIDGE, LM.NOSE_TIP, LM.LEFT_ALARE, LM.RIGHT_ALARE, LM.MENTOLABIAL_DIP]) {
      const p = toScreen(lm[idx]);
      ctx2d.beginPath();
      ctx2d.arc(p.x, p.y, 3.2, 0, Math.PI * 2);
      ctx2d.fill();
    }

    // Draw holographic mesh triangles in webcam mesh mode
    if (mode === "webcam" && activeOverlay === "mesh") {
      ctx2d.strokeStyle = "rgba(56, 189, 248, 0.22)";
      ctx2d.lineWidth = 0.8;
      ctx2d.beginPath();
      for (const [a, b, c] of HOLO_MESH_TRIANGLES) {
        const pa = toScreen(lm[a]);
        const pb = toScreen(lm[b]);
        const pc = toScreen(lm[c]);
        ctx2d.moveTo(pa.x, pa.y);
        ctx2d.lineTo(pb.x, pb.y);
        ctx2d.lineTo(pc.x, pc.y);
        ctx2d.closePath();
      }
      ctx2d.stroke();
    }
  }

  // Draw 3D Ear Anchors & Sunglass Temple Arm Paths
  const ears = estimateEarGeometry(
    analysis,
    latestSurface
      ? { left: latestSurface.hair.leftEarHairOcclusion, right: latestSurface.hair.rightEarHairOcclusion }
      : undefined
  );

  if (chkEars.checked) {
    const drawArm = (path: [Point3D, Point3D, Point3D], vis: number) => {
      if (vis < 0.2) return;
      ctx2d.save();
      ctx2d.strokeStyle = `rgba(251, 191, 36, ${Math.min(0.95, vis)})`;
      ctx2d.lineWidth = 2.4;
      ctx2d.setLineDash([5, 4]);
      ctx2d.beginPath();
      path.forEach((pt, i) => {
        const sp = toScreen(pt);
        if (i === 0) ctx2d.moveTo(sp.x, sp.y);
        else ctx2d.lineTo(sp.x, sp.y);
      });
      ctx2d.stroke();
      const hook = toScreen(path[2]);
      ctx2d.setLineDash([]);
      ctx2d.fillStyle = "#fbbf24";
      ctx2d.beginPath();
      ctx2d.arc(hook.x, hook.y, 4.5, 0, Math.PI * 2);
      ctx2d.fill();
      ctx2d.restore();
    };
    drawArm(ears.sunglassTemplePathLeft, ears.leftEar.visibility);
    drawArm(ears.sunglassTemplePathRight, ears.rightEar.visibility);
  }

  return ears;
}

function updateUI(analysis: LiveFaceAnalysis, ears: ReturnType<typeof estimateEarGeometry>) {
  const m = analysis.measurements;
  hudStatus.textContent = analysis.isReadyForFrontCapture
    ? "Front Aligned"
    : analysis.isReadyForSideCapture
      ? "Side Profile Aligned"
      : mode === "sandbox"
        ? "Sandbox Active"
        : "Adjust Pose";
  hudScale.textContent = `Scale: ${analysis.mmPerPx.toFixed(3)} mm/px`;
  hudGuidance.textContent = analysis.guidanceMessage;

  metricsGrid.innerHTML = [
    ["IPD", `${m.interpupillaryDistanceMm.toFixed(1)} mm`],
    ["Face Width", `${m.faceWidthMm.toFixed(1)} mm`],
    ["Nose Width", `${m.noseWidthMm.toFixed(1)} mm`],
    ["Bridge Height", `${m.nasalBridgeHeightMm.toFixed(1)} mm (${m.nasalBridgeProfile})`],
    ["Bridge → Chin Dip", `${m.noseBridgeToChinDipMm.toFixed(1)} mm`],
    ["Temple / Jaw", `${m.templeWidthMm.toFixed(0)} / ${m.jawWidthMm.toFixed(0)} mm`],
    ["Symmetry Score", `${m.facialSymmetryScore.toFixed(0)} / 100`],
    ["Head Pose (Y/P/R)", `${analysis.headPose.yawDeg.toFixed(0)}° / ${analysis.headPose.pitchDeg.toFixed(0)}° / ${analysis.headPose.rollDeg.toFixed(0)}°`],
  ]
    .map(([k, v]) => `<div class="metric-tile"><div class="metric-label">${k}</div><div class="metric-val">${v}</div></div>`)
    .join("");

  const beardLabel = latestSurface ? latestSurface.facialHair.level.replace(/_/g, " ") : "Webcam Required";
  const hairLabel = latestSurface ? latestSurface.hair.foreheadCoverage.replace(/_/g, " ") : "Webcam Required";
  const sealImpact = latestSurface ? `${latestSurface.facialHair.sealImpactScore}/100` : "--";

  earSurfaceGrid.innerHTML = [
    ["Temple Arm Spec", `${ears.recommendedTempleSpecMm} mm (${ears.templeArmLengthMm.toFixed(1)} mm)`],
    ["Ear Height Offset", `${ears.earHeightOffsetMm >= 0 ? "+" : ""}${ears.earHeightOffsetMm.toFixed(1)} mm`],
    ["Ear Visibility (L/R)", `${Math.round(ears.leftEar.visibility * 100)}% / ${Math.round(ears.rightEar.visibility * 100)}%`],
    ["Facial Hair / Beard", beardLabel],
    ["Forehead Hairline", hairLabel],
    ["Mask Seal Impact", sealImpact],
  ]
    .map(([k, v]) => `<div class="metric-tile"><div class="metric-label">${k}</div><div class="metric-val">${v}</div></div>`)
    .join("");

  const eye = recommendEyewearFit(m);
  const ski = recommendSkiGoggleFit(m);
  const resp = recommendRespiratorFit(m);
  const vr = recommendVrHeadsetFit(m);

  verticalsGrid.innerHTML = `
    <div class="v-card">
      <div class="v-tag">Eyewear &amp; Sunglasses</div>
      <div class="v-main">${eye.specCode}</div>
      <div class="v-detail">Frame: <strong>${eye.frameWidthCategory}</strong> · Bridge: <strong>${eye.bridgeFit.replace(/_/g, " ")}</strong></div>
      <div class="v-detail">Ear Temple Arm: <strong>${ears.recommendedTempleSpecMm} mm</strong> · IPD: <strong>${eye.ipdMm} mm</strong></div>
    </div>
    <div class="v-card">
      <div class="v-tag">Ski / Snowboard Goggles</div>
      <div class="v-main">Size ${ski.size}</div>
      <div class="v-detail">Low-Bridge / Asian Fit: <strong>${ski.lowBridgeFitRecommended ? "Recommended" : "Standard"}</strong></div>
      <div class="v-detail">${ski.rationale}</div>
    </div>
    <div class="v-card">
      <div class="v-tag">Respirator / CPAP Seal</div>
      <div class="v-main">Size ${resp.size}</div>
      <div class="v-detail">Nasal Bridge: <strong>${m.nasalBridgeProfile}</strong> · Beard Impact: <strong>${sealImpact}</strong></div>
      <div class="v-detail">${resp.sealRiskNotes[0] ?? "Standard seal geometry"}</div>
    </div>
    <div class="v-card">
      <div class="v-tag">VR / MR Headset</div>
      <div class="v-main">IPD ${vr.ipdSettingBracket}</div>
      <div class="v-detail">Exact IPD: <strong>${vr.ipdMm} mm</strong> · Light-Leak Risk: <strong>${vr.lightLeakRisk}</strong></div>
      <div class="v-detail">Interface: <strong>${vr.recommendedInterface}</strong></div>
    </div>
  `;
}

function renderFrame(analysis: LiveFaceAnalysis, w: number, h: number) {
  const ears = draw2DOverlays(analysis, w, h);

  if (activeOverlay !== "mesh") {
    const asset = OVERLAY_ASSETS[activeOverlay];
    glRenderer.renderOverlay(analysis, asset.spec, w, h, 1.0, 1.0, {
      physicalWidthMm: asset.physicalWidthMm,
      enableHeadOcclusion: true,
      lighting: latestSurface
        ? {
            ambientRgb: [
              Math.min(1.15, Math.max(0.85, latestSurface.skinBaselineRgb[0] / 170)),
              Math.min(1.15, Math.max(0.85, latestSurface.skinBaselineRgb[1] / 145)),
              Math.min(1.15, Math.max(0.85, latestSurface.skinBaselineRgb[2] / 125)),
            ],
            specularStrength: 0.24,
          }
        : { specularStrength: 0.22 },
    });
  } else {
    glRenderer.clear(w, h);
  }

  updateUI(analysis, ears);
}

function runSandboxTick() {
  const { w, h } = resizeCanvases();
  const lm = buildSyntheticLandmarks();
  const analysis = analyzeFrame(lm, 960, 720, undefined, w, h);
  if (analysis) {
    renderFrame(analysis, w, h);
  }
}

async function runWebcamLoop() {
  if (mode !== "webcam") return;
  const now = performance.now();
  const dt = now - lastFrameTs;
  if (dt > 0) hudFps.textContent = `${Math.min(60, Math.round(1000 / dt))} fps`;
  lastFrameTs = now;

  try {
    const landmarker = await (landmarkerPromise ??= tracker.getVideoLandmarker());
    const lm = tracker.detectVideoLandmarks(landmarker, video, now, true);
    const { w, h } = resizeCanvases();
    if (lm) {
      const analysis = analyzeFrame(lm, video.videoWidth, video.videoHeight, undefined, w, h);
      if (analysis) {
        frameCounter++;
        if (frameCounter % 12 === 0 && sampleCtx && video.videoWidth > 0) {
          sampleCanvas.width = 320;
          sampleCanvas.height = Math.round((320 * video.videoHeight) / video.videoWidth);
          sampleCtx.save();
          sampleCtx.scale(-1, 1);
          sampleCtx.drawImage(video, -sampleCanvas.width, 0, sampleCanvas.width, sampleCanvas.height);
          sampleCtx.restore();
          const imgData = sampleCtx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height);
          latestSurface = analyzeFacialSurface(imgData, analysis);
        }

        const snap = session.getSnapshot();
        if (snap.stage === "FRONT_CAPTURE" || snap.stage === "SIDE_PROFILE_CAPTURE") {
          const updated = session.pushFrame(analysis);
          sessionStatus.textContent =
            updated.stage === "COMPLETE"
              ? "Scan Complete! (Fused Front + Side)"
              : `${updated.stage.replace(/_/g, " ")} · F:${Math.round(updated.frontProgress * 100)}% S:${Math.round(updated.sideProgress * 100)}%`;
        }

        renderFrame(analysis, w, h);
      }
    }
  } catch (err) {
    hudGuidance.textContent = `Tracker error: ${err instanceof Error ? err.message : String(err)}`;
  }
  rafId = requestAnimationFrame(runWebcamLoop);
}

async function startWebcam() {
  mode = "webcam";
  btnModeWebcam.classList.add("active");
  btnModeSandbox.classList.remove("active");
  sandboxControls.classList.add("hidden");
  webcamControls.classList.remove("hidden");
  hudGuidance.textContent = "Starting on-device camera & MediaPipe WASM...";

  try {
    const isPortrait = window.innerHeight > window.innerWidth;
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: isPortrait ? 1080 : 1280 },
        height: { ideal: isPortrait ? 1920 : 960 },
      },
      audio: false,
    });
    video.srcObject = stream;
    video.classList.add("active");
    await video.play();
    rafId = requestAnimationFrame(runWebcamLoop);
  } catch (err) {
    hudGuidance.textContent = `Camera unavailable (${err instanceof Error ? err.message : "denied"}) — switched back to 3D Sandbox.`;
    stopWebcam();
  }
}

function stopWebcam() {
  cancelAnimationFrame(rafId);
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  video.classList.remove("active");
  latestSurface = null;
  mode = "sandbox";
  btnModeSandbox.classList.add("active");
  btnModeWebcam.classList.remove("active");
  sandboxControls.classList.remove("hidden");
  webcamControls.classList.add("hidden");
  glRenderer.resetSmoothing();
  runSandboxTick();
}

// Wire controls
btnModeSandbox.addEventListener("click", stopWebcam);
btnModeWebcam.addEventListener("click", () => void startWebcam());
btnStopWebcam.addEventListener("click", stopWebcam);
btnStartSession.addEventListener("click", () => {
  session.reset();
  session.start();
  sessionStatus.textContent = "Front Capture: Hold still...";
});

document.querySelectorAll<HTMLButtonElement>(".ov-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".ov-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeOverlay = btn.dataset.overlay as typeof activeOverlay;
    if (mode === "sandbox") runSandboxTick();
  });
});

const syncSliderLabels = () => {
  document.getElementById("valYaw")!.textContent = `${slYaw.value}°`;
  document.getElementById("valPitch")!.textContent = `${slPitch.value}°`;
  document.getElementById("valRoll")!.textContent = `${slRoll.value}°`;
  document.getElementById("valIpd")!.textContent = `${slIpd.value} mm`;
  document.getElementById("valFaceW")!.textContent = `${slFaceW.value} mm`;
  document.getElementById("valNoseW")!.textContent = `${slNoseW.value} mm`;
  document.getElementById("valBridgeH")!.textContent = `${slBridgeH.value} mm`;
  if (mode === "sandbox") runSandboxTick();
};

[slYaw, slPitch, slRoll, slIpd, slFaceW, slNoseW, slBridgeH, chkBlink, chkEars].forEach((el) => {
  el.addEventListener("input", syncSliderLabels);
  el.addEventListener("change", syncSliderLabels);
});

window.addEventListener("resize", () => {
  if (mode === "sandbox") runSandboxTick();
});

// Initial render
syncSliderLabels();
