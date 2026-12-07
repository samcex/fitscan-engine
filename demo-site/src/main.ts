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

interface StudioDataset {
  width: number;
  height: number;
  yaws: number[];
  keys: string[];
  frames: Record<string, [number, number, number][]>;
}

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
const valYaw = document.getElementById("valYaw")!;
const chkOrbit = document.getElementById("chkOrbit") as HTMLInputElement;
const chkCalipers = document.getElementById("chkCalipers") as HTMLInputElement;
const chkEars = document.getElementById("chkEars") as HTMLInputElement;
const chkBlink = document.getElementById("chkBlink") as HTMLInputElement;

let mode: "sandbox" | "webcam" = "sandbox";
let activeOverlay: "mesh" | "wayfarer" | "aviator" = "mesh";
let stream: MediaStream | null = null;
let rafId = 0;
let lastFrameTs = performance.now();
let frameCounter = 0;
let latestSurface: SurfaceAnalysisResult | null = null;
let studioData: StudioDataset | null = null;
const studioImages = new Map<string, HTMLImageElement>();
let studioSurfaceDone = false;
let orbitPhase = 0;

const session = new ScanSession({ frontTargetFrames: 8, sideTargetFrames: 6 });

const tracker = new OnDeviceFaceTracker({
  wasmBaseUrl: "./wasm",
  modelAssetPath: "./models/face_landmarker.task",
});
let landmarkerPromise: ReturnType<OnDeviceFaceTracker["getVideoLandmarker"]> | null = null;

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

async function loadStudioDataset(): Promise<void> {
  const resp = await fetch("./studio/studio-landmarks.json");
  const data = (await resp.json()) as StudioDataset;
  studioData = data;
  slYaw.max = String(data.keys.length - 1);
  const centerIdx = Math.floor(data.keys.length / 2);
  slYaw.value = String(centerIdx);

  // Preload center frame first, then remaining frames in background
  const preload = (key: string) =>
    new Promise<void>((resolve) => {
      const img = new Image();
      img.onload = () => {
        studioImages.set(key, img);
        resolve();
      };
      img.onerror = () => resolve();
      img.src = `./studio/${key}.webp`;
    });

  await preload(data.keys[centerIdx]);
  data.keys.forEach((k, i) => {
    if (i !== centerIdx) void preload(k);
  });
}

function drawCaliperLine(
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  label: string,
  color: string,
  labelOffsetY = -10
) {
  ctx2d.save();
  ctx2d.strokeStyle = color;
  ctx2d.lineWidth = 1.4;
  ctx2d.beginPath();
  ctx2d.moveTo(p1.x, p1.y);
  ctx2d.lineTo(p2.x, p2.y);
  ctx2d.stroke();

  // End ticks
  for (const p of [p1, p2]) {
    ctx2d.fillStyle = color;
    ctx2d.beginPath();
    ctx2d.arc(p.x, p.y, 2.8, 0, Math.PI * 2);
    ctx2d.fill();
  }

  // Precision pill label
  const mx = (p1.x + p2.x) / 2;
  const my = (p1.y + p2.y) / 2 + labelOffsetY;
  ctx2d.font = "600 10.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', monospace";
  const tw = ctx2d.measureText(label).width;
  const padX = 6;
  const bh = 16;
  ctx2d.fillStyle = "rgba(5, 10, 20, 0.84)";
  ctx2d.strokeStyle = color;
  ctx2d.lineWidth = 0.9;
  ctx2d.beginPath();
  ctx2d.roundRect(mx - tw / 2 - padX, my - bh / 2, tw + padX * 2, bh, 5);
  ctx2d.fill();
  ctx2d.stroke();

  ctx2d.fillStyle = "#f8fafc";
  ctx2d.textAlign = "center";
  ctx2d.textBaseline = "middle";
  ctx2d.fillText(label, mx, my + 0.5);
  ctx2d.restore();
}

function draw2DOverlays(
  analysis: LiveFaceAnalysis,
  w: number,
  h: number,
  bgImage?: HTMLImageElement
) {
  ctx2d.clearRect(0, 0, w, h);

  const fw = analysis.frameWidth;
  const fh = analysis.frameHeight;
  // In live webcam mode, use contain scaling so the full un-cropped selfie camera view is shown (never zoomed in!)
  const fitScale = mode === "webcam" ? Math.min(w / fw, h / fh) : Math.max(w / fw, h / fh);
  const ox = (w - fw * fitScale) / 2;
  const oy = (h - fh * fitScale) / 2;

  if (bgImage) {
    ctx2d.drawImage(bgImage, ox, oy, fw * fitScale, fh * fitScale);
    // Subtle studio vignette
    const grad = ctx2d.createRadialGradient(w * 0.5, h * 0.48, w * 0.18, w * 0.5, h * 0.5, w * 0.72);
    grad.addColorStop(0, "rgba(0,0,0,0)");
    grad.addColorStop(1, "rgba(4,8,18,0.52)");
    ctx2d.fillStyle = grad;
    ctx2d.fillRect(0, 0, w, h);
  }

  const toScreen = (p: Point3D) => ({
    x: p.x * fw * fitScale + ox,
    y: p.y * fh * fitScale + oy,
  });

  const lm = analysis.landmarks;

  if (activeOverlay === "mesh") {
    // Crisp 478-point LiDAR triangulation wireframe
    ctx2d.save();
    ctx2d.strokeStyle = "rgba(56, 189, 248, 0.24)";
    ctx2d.lineWidth = 0.75;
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

    // Subtle anatomical contour lines (face oval, eye orbits, nose ridge, lips)
    const drawChain = (indices: readonly number[], color: string, closed = false) => {
      ctx2d.strokeStyle = color;
      ctx2d.lineWidth = 1.05;
      ctx2d.beginPath();
      indices.forEach((idx, i) => {
        const p = toScreen(lm[idx]);
        if (i === 0) ctx2d.moveTo(p.x, p.y);
        else ctx2d.lineTo(p.x, p.y);
      });
      if (closed) ctx2d.closePath();
      ctx2d.stroke();
    };
    drawChain(FACE_OVAL_CONTOUR, "rgba(56, 189, 248, 0.42)", true);
    drawChain(HOLO_EYE_LEFT, "rgba(52, 211, 153, 0.55)", true);
    drawChain(HOLO_EYE_RIGHT, "rgba(52, 211, 153, 0.55)", true);
    drawChain(HOLO_NOSE_RIDGE, "rgba(56, 189, 248, 0.65)", false);
    drawChain(HOLO_LIPS_OUTER, "rgba(148, 163, 184, 0.35)", true);

    // Animated horizontal LiDAR scanline beam
    const scanY = ((performance.now() * 0.08) % (h * 0.72)) + h * 0.14;
    const beam = ctx2d.createLinearGradient(0, scanY - 18, 0, scanY + 18);
    beam.addColorStop(0, "rgba(56, 189, 248, 0)");
    beam.addColorStop(0.5, "rgba(56, 189, 248, 0.24)");
    beam.addColorStop(1, "rgba(56, 189, 248, 0)");
    ctx2d.fillStyle = beam;
    ctx2d.fillRect(0, scanY - 18, w, 36);
    ctx2d.restore();
  }

  // Precision millimeter calipers (well-spaced vertical offsets so labels never collide)
  if (chkCalipers.checked) {
    const m = analysis.measurements;
    drawCaliperLine(
      toScreen(lm[LM.LEFT_IRIS_CENTER]),
      toScreen(lm[LM.RIGHT_IRIS_CENTER]),
      `IPD ${m.interpupillaryDistanceMm.toFixed(1)} mm`,
      "#34d399",
      -20
    );
    drawCaliperLine(
      toScreen(lm[LM.LEFT_ALARE]),
      toScreen(lm[LM.RIGHT_ALARE]),
      `Nose ${m.noseWidthMm.toFixed(1)} mm`,
      "#38bdf8",
      -16
    );
    drawCaliperLine(
      toScreen(lm[LM.FACE_LEFT_CHEEK]),
      toScreen(lm[LM.FACE_RIGHT_CHEEK]),
      `Face ${m.faceWidthMm.toFixed(1)} mm`,
      "rgba(167, 139, 250, 0.92)",
      22
    );
  }

  const ears = estimateEarGeometry(
    analysis,
    latestSurface
      ? { left: latestSurface.hair.leftEarHairOcclusion, right: latestSurface.hair.rightEarHairOcclusion }
      : undefined
  );

  // 3D Ear Anchors & Sunglass Temple Arm Paths
  if (chkEars.checked) {
    const drawArm = (path: [Point3D, Point3D, Point3D], vis: number) => {
      if (vis < 0.2) return;
      ctx2d.save();
      ctx2d.strokeStyle = `rgba(251, 191, 36, ${Math.min(0.92, vis)})`;
      ctx2d.lineWidth = 2.0;
      ctx2d.setLineDash([4, 3]);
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
      ctx2d.arc(hook.x, hook.y, 4, 0, Math.PI * 2);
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
  hudStatus.textContent =
    mode === "sandbox"
      ? "PBR 3D Studio Scan · 478 pts"
      : analysis.isReadyForFrontCapture
        ? "Front Aligned"
        : analysis.isReadyForSideCapture
          ? "Side Profile Aligned"
          : "Adjust Pose";
  hudScale.textContent = `Scale: ${analysis.mmPerPx.toFixed(3)} mm/px`;
  hudGuidance.textContent =
    mode === "sandbox"
      ? `Real 478-point MediaPipe landmarks on PBR 3D studio head · Yaw ${analysis.headPose.yawDeg.toFixed(1)}°`
      : analysis.guidanceMessage;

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

  const beardLabel = latestSurface ? latestSurface.facialHair.level.replace(/_/g, " ") : "Sampling...";
  const hairLabel = latestSurface ? latestSurface.hair.foreheadCoverage.replace(/_/g, " ") : "Sampling...";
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

function renderFrame(
  analysis: LiveFaceAnalysis,
  w: number,
  h: number,
  bgImage?: HTMLImageElement
) {
  const ears = draw2DOverlays(analysis, w, h, bgImage);

  if (activeOverlay !== "mesh") {
    const asset = OVERLAY_ASSETS[activeOverlay];
    glRenderer.renderOverlay(analysis, asset.spec, w, h, 1.0, 1.0, {
      physicalWidthMm: asset.physicalWidthMm,
      enableHeadOcclusion: true,
      lighting: latestSurface
        ? {
            ambientRgb: [
              Math.min(1.12, Math.max(0.88, latestSurface.skinBaselineRgb[0] / 170)),
              Math.min(1.12, Math.max(0.88, latestSurface.skinBaselineRgb[1] / 145)),
              Math.min(1.12, Math.max(0.88, latestSurface.skinBaselineRgb[2] / 125)),
            ],
            specularStrength: 0.25,
          }
        : { specularStrength: 0.22 },
    });
  } else {
    glRenderer.clear(w, h);
  }

  updateUI(analysis, ears);
}

function runStudioLoop() {
  if (mode !== "sandbox") return;
  const now = performance.now();
  const dt = now - lastFrameTs;
  if (dt > 0 && dt < 200) hudFps.textContent = `${Math.max(15, Math.min(60, Math.round(1000 / dt)))} fps`;
  lastFrameTs = now;

  if (studioData && studioData.keys.length > 0) {
    let idx = Number(slYaw.value);
    if (chkOrbit.checked) {
      orbitPhase += 0.018;
      const norm = (Math.sin(orbitPhase) + 1) * 0.5;
      idx = Math.round(norm * (studioData.keys.length - 1));
      slYaw.value = String(idx);
    }
    const key = studioData.keys[Math.min(studioData.keys.length - 1, Math.max(0, idx))];
    valYaw.textContent = `${studioData.yaws[idx].toFixed(1)}°`;

    const rawPts = studioData.frames[key];
    const lm: Point3D[] = rawPts.map(([x, y, z]) => ({ x, y, z }));
    if (chkBlink.checked) {
      const lc = lm[LM.LEFT_IRIS_CENTER];
      const rc = lm[LM.RIGHT_IRIS_CENTER];
      lm[LM.LEFT_IRIS_TOP] = { ...lc, y: lc.y - 0.001 };
      lm[LM.LEFT_IRIS_BOTTOM] = { ...lc, y: lc.y + 0.001 };
      lm[LM.RIGHT_IRIS_TOP] = { ...rc, y: rc.y - 0.001 };
      lm[LM.RIGHT_IRIS_BOTTOM] = { ...rc, y: rc.y + 0.001 };
    }

    const { w, h } = resizeCanvases();
    const analysis = analyzeFrame(lm, studioData.width, studioData.height, undefined, w, h);
    const bgImg = studioImages.get(key) ?? studioImages.values().next().value;

    if (analysis && bgImg) {
      if (!studioSurfaceDone && sampleCtx) {
        sampleCanvas.width = 320;
        sampleCanvas.height = Math.round((320 * studioData.height) / studioData.width);
        sampleCtx.drawImage(bgImg, 0, 0, sampleCanvas.width, sampleCanvas.height);
        const imgData = sampleCtx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height);
        latestSurface = analyzeFacialSurface(imgData, analysis);
        studioSurfaceDone = true;
      }
      renderFrame(analysis, w, h, bgImg);
    }
  }

  rafId = requestAnimationFrame(runStudioLoop);
}

async function runWebcamLoop() {
  if (mode !== "webcam") return;
  const now = performance.now();
  const dt = now - lastFrameTs;
  if (dt > 0 && dt < 200) hudFps.textContent = `${Math.max(15, Math.min(60, Math.round(1000 / dt)))} fps`;
  lastFrameTs = now;

  try {
    const landmarker = await (landmarkerPromise ??= tracker.getVideoLandmarker());
    const lm = tracker.detectVideoLandmarks(landmarker, video, now, true);
    const { w, h } = resizeCanvases();
    if (lm) {
      // Omit viewport crop args because live video uses object-fit: contain (un-cropped full sensor frame)
      const analysis = analyzeFrame(lm, video.videoWidth, video.videoHeight);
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
          if (updated.stage === "COMPLETE" && updated.finalMeasurements) {
            const finalAnalysis: LiveFaceAnalysis = {
              ...analysis,
              measurements: updated.finalMeasurements,
            };
            const finalEars = estimateEarGeometry(
              finalAnalysis,
              latestSurface
                ? { left: latestSurface.hair.leftEarHairOcclusion, right: latestSurface.hair.rightEarHairOcclusion }
                : undefined
            );
            sessionStatus.textContent = "✓ Scan Complete";
            btnStartSession.textContent = "Guided 3D Scan";
            // Exit live camera & display the captured fused 3D results on the main dashboard
            stopWebcam(true);
            updateUI(finalAnalysis, finalEars);
            hudStatus.textContent = "✓ Live 3D Scan Captured";
            hudGuidance.textContent = "Live Front + Side 3D scan complete — all millimeter sizing cards updated!";
            return;
          } else if (updated.stage === "FRONT_CAPTURE") {
            const pct = Math.round(updated.frontProgress * 100);
            sessionStatus.textContent = `Front ${pct}%`;
            hudGuidance.textContent = analysis.isReadyForFrontCapture
              ? `Auto-capturing Front (${pct}%) — hold still...`
              : analysis.guidanceMessage;
          } else if (updated.stage === "SIDE_PROFILE_CAPTURE") {
            const pct = Math.round(updated.sideProgress * 100);
            sessionStatus.textContent = `Side ${pct}%`;
            hudGuidance.textContent = analysis.isReadyForSideCapture
              ? `Auto-capturing Side Profile (${pct}%) — hold...`
              : "Front captured! Now turn your head ~40° sideways";
          }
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
  cancelAnimationFrame(rafId);
  mode = "webcam";
  latestSurface = null;
  document.body.classList.add("live-scan-mode");
  btnModeWebcam.classList.add("active");
  btnModeSandbox.classList.remove("active");
  sandboxControls.classList.add("hidden");
  webcamControls.classList.remove("hidden");
  hudGuidance.textContent = "Starting on-device camera & MediaPipe WASM...";

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 960 },
      },
      audio: false,
    });
    video.srcObject = stream;
    video.classList.add("active");
    await video.play();
    rafId = requestAnimationFrame(runWebcamLoop);
  } catch (err) {
    hudGuidance.textContent = `Camera unavailable (${err instanceof Error ? err.message : "denied"}) — switched back to 3D Studio Scan.`;
    stopWebcam();
  }
}

function stopWebcam(preserveResults = false) {
  cancelAnimationFrame(rafId);
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  video.classList.remove("active");
  if (!preserveResults) {
    latestSurface = null;
    studioSurfaceDone = false;
  }
  mode = "sandbox";
  document.body.classList.remove("live-scan-mode");
  btnModeSandbox.classList.add("active");
  btnModeWebcam.classList.remove("active");
  sandboxControls.classList.remove("hidden");
  webcamControls.classList.add("hidden");
  glRenderer.resetSmoothing();
  if (!preserveResults) {
    rafId = requestAnimationFrame(runStudioLoop);
  }
}

btnModeSandbox.addEventListener("click", () => stopWebcam(false));
btnModeWebcam.addEventListener("click", () => void startWebcam());
btnStopWebcam.addEventListener("click", () => stopWebcam(false));
btnStartSession.addEventListener("click", () => {
  const cur = session.getSnapshot();
  if (cur.stage === "FRONT_CAPTURE" || cur.stage === "SIDE_PROFILE_CAPTURE") {
    // Allow skipping side profile if front is already captured
    if (cur.stage === "SIDE_PROFILE_CAPTURE") {
      session.skipSideProfile();
      return;
    }
  }
  session.reset();
  session.start();
  btnStartSession.textContent = "Scanning...";
  sessionStatus.textContent = "Front 0%";
});

document.querySelectorAll<HTMLButtonElement>(".ov-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".ov-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeOverlay = btn.dataset.overlay as typeof activeOverlay;
  });
});

slYaw.addEventListener("input", () => {
  chkOrbit.checked = false;
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && mode === "webcam") {
    stopWebcam();
  }
});

void loadStudioDataset().then(() => {
  rafId = requestAnimationFrame(runStudioLoop);
});
