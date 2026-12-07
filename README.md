# FitScan Engine

**100% on-device, millimeter-accurate 3D facial anthropometry, ear/hair/beard vision, and photorealistic 60 fps WebGL AR try-on engine in TypeScript.**

[![CI](https://github.com/samcex/fitscan-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/samcex/fitscan-engine/actions/workflows/ci.yml)
[![License: AGPL-3.0 / Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%7C%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6.svg)](https://www.typescriptlang.org/)
[![Zero Cloud Uploads](https://img.shields.io/badge/Privacy-100%25%20On--Device%20(GDPR%20%2F%20Swiss%20revDSG)-10b981.svg)](#privacy--compliance)

> **Live Interactive Demo:** [**fitscan-engine-demo.netlify.app**](https://fitscan-engine-demo.netlify.app) *(Live Webcam 3D Scan + 3D Sandbox — zero uploads)*
>
> **Live Production App:** Powers [**maskfit.ch**](https://maskfit.ch) — built by **Samir Xhaferi (`samcex`)**.

---

## Why FitScan Engine?

Most browser-based AR try-on libraries only paste flat stickers onto 2D face boxes without real millimeter scale, or upload customer selfies to cloud servers (creating GDPR / Swiss revDSG biometric compliance headaches).

**FitScan Engine** runs **100% locally in the browser** via WebAssembly + WebGL and delivers calibrated millimeter measurements + real-life curved 3D AR rendering:

- **16-Metric Millimeter 3D Anthropometry:** Extracts **IPD (pupillary distance)**, **intercanthal width**, **bizygomatic face width**, **temple width**, **jaw width**, **face height**, **nasal width**, **nasal bridge height & width**, **nose projection**, **under-nose length**, **mouth width**, **chin profile**, and **bilateral facial symmetry score (0–100)**.
- **3D Ear & Sunglass Temple-Arm Estimation (`earEstimator`):** Estimates 3D ear-top (helix crest), tragus, and lobe anchors with yaw-aware visibility, millimeter **temple-arm length (`135 / 140 / 145 / 150 mm`)**, vertical ear-height offset (for pantoscopic sunglass tilt), and 3-point AR temple-arm paths.
- **On-Device Hair & Beard/Stubble Detection (`surfaceAnalyzer`):** Zero-extra-model pixel-patch computer vision on `ImageData` detecting **clean-shaven / stubble / short beard / full beard** (including light & grey beards via multi-scale local texture energy + YCbCr chroma + luminance delta), **mustache presence**, **mask/respirator seal impact score**, **forehead bangs**, and **hair-over-ear occlusion**.
- **Photorealistic 12×10 Curved WebGL AR Renderer (`webglOverlayRenderer` + `realisticFitMesh`):**
  - **240-triangle cylindrical face mesh** wrapping smoothly around the nose bridge and cheekbones.
  - **1:1 real-life physical millimeter scaling** (`physicalWidthMm / mmPerPx`) so a 138 mm pair of sunglasses or a Medium CPAP/respirator cushion renders at true physical size on the user's face.
  - **Head-turn silhouette occlusion masking** so far-side straps and temple arms disappear naturally behind the cheek when turning sideways.
  - **Ambient room-light matching + Fresnel specular sheen + contact drop shadow** with automatic WebGL context-loss recovery.
- **Dual Calibration & Signal Stabilization:**
  - **Iris Auto-Scale (`11.7 mm` HVID)** with **blink/squint vertical guard** + **ISO/IEC 7810 ID-1 Card Calibration (`85.6 mm`)**.
  - **One-Euro Filter (`smoother`)** for jitter-free 60 fps head pose & AR tracking with zero lag on fast turns.
  - **Guided `ScanSession` State Machine** (`IDLE → FRONT_CAPTURE → SIDE_PROFILE_CAPTURE → COMPLETE`) with confidence gating, wobble decay, locked frontal scale, and N-frame median outlier rejection.
- **Built-In Vertical Sizing Engines (`sizingPresets`):** Out-of-the-box millimeter-to-size mappers for **Eyewear (`L-B-T` spec code + bridge fit)**, **Ski Goggles**, **Industrial/Medical Respirators**, and **VR/MR Headsets**.

---

## Performance Benchmarks

Measured on Node v22 (`linux/x64`, `1280×720` frame, 500 warm-up iterations — reproduce with `npm run build && npm run bench`):

| Operation | Iterations | Mean (ms) | p50 (ms) | p99 (ms) | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| `analyzeFrame` (478 landmarks) | 10,000 | **0.0044 ms** | 0.0031 ms | 0.0146 ms | **225,000+ fps** |
| `extractSideProfileSample + aggregate` | 2,000 | **0.0206 ms** | 0.0189 ms | 0.0759 ms | **48,500+ fps** |
| `calibrateWithCard` (85.6 mm ID-1) | 2,000 | **0.0027 ms** | 0.0025 ms | 0.0035 ms | **363,000+ fps** |

---

## Architecture

```text
Camera Stream (Portrait-Aware HD)
        │
        ▼
OnDeviceFaceTracker (MediaPipe 478 Landmarks · Self-Hosted WASM · GPU → CPU fallback)
        │
        ├──▶ analyzeFrame() ──▶ Head Pose + Blink-Guarded Iris Scale + 16 mm Metrics + Symmetry
        │         ├──▶ ScanSession (FRONT 8-frame median → locked scale → SIDE 6-frame fusion)
        │         ├──▶ calibrateWithCard(85.6mm)    (sub-mm personal iris & IPD lock)
        │         ├──▶ estimateEarGeometry()        (3D ear anchors + 135–150mm temple arm)
        │         ├──▶ analyzeFacialSurface()       (on-device beard/stubble + hair/ear occlusion)
        │         └──▶ sizingPresets                (Eyewear L-B-T · Ski Goggles · Respirator · VR)
        │
        └──▶ WebGLOverlayRenderer (12×10 Curved Mesh · 1:1 mm Scale · Head Occlusion · 1€ Filter)
```

---

## Quick Start

```ts
import {
  OnDeviceFaceTracker,
  WebGLOverlayRenderer,
  OVERLAY_PRESETS,
  ScanSession,
  analyzeFrame,
  estimateEarGeometry,
  analyzeFacialSurface,
  recommendEyewearFit,
} from "@samcex/fitscan-engine";

// 1. Initialize 100% on-device tracker (self-host WASM & model for zero external requests)
const tracker = new OnDeviceFaceTracker({
  wasmBaseUrl: "/wasm",
  modelAssetPath: "/models/face_landmarker.task",
});
const landmarker = await tracker.getVideoLandmarker();
const session = new ScanSession({ frontTargetFrames: 8, sideTargetFrames: 6 });
session.start();

// 2. Analyze live frames in your requestAnimationFrame loop
const landmarks = tracker.detectVideoLandmarks(landmarker, videoEl, performance.now(), true);
if (landmarks) {
  const analysis = analyzeFrame(
    landmarks,
    videoEl.videoWidth,
    videoEl.videoHeight,
    undefined,
    canvasEl.clientWidth,
    canvasEl.clientHeight
  );

  if (analysis) {
    const surface = analyzeFacialSurface(frameImageData, analysis);
    const ears = estimateEarGeometry(analysis, {
      left: surface.hair.leftEarHairOcclusion,
      right: surface.hair.rightEarHairOcclusion,
    });
    const eyewear = recommendEyewearFit(analysis.measurements);
    const snap = session.pushFrame(analysis);

    console.log({
      eyewearSpec: eyewear.specCode,          // e.g. "52-18-145"
      templeArmMm: ears.recommendedTempleSpecMm,
      beard: surface.facialHair.level,        // "CLEAN_SHAVEN" | "STUBBLE" | "SHORT_BEARD" | "FULL_BEARD"
      stage: snap.stage,
    });

    // 3. Render photorealistic 1:1 physical-scale AR try-on at 60 fps
    renderer.renderOverlay(
      analysis,
      {
        id: "wayfarer_140mm",
        imageUrl: "/assets/wayfarer.png",
        placement: OVERLAY_PRESETS.EYEWEAR,
      },
      canvasEl.width,
      canvasEl.height,
      1.0,
      1.0,
      { physicalWidthMm: 140, enableHeadOcclusion: true }
    );
  }
}
```

---

## Interactive Sandbox Demo

Run the zero-build interactive 3D face sandbox locally (works with or without a webcam):

```bash
npm install
npm run build
npx serve .
# Open http://localhost:3000/demo/
```

---

## Development & Tests

```bash
npm install
npm run typecheck   # Strict TypeScript check
npm test            # Full Vitest suite (53 tests across geometry, smoother, session, sizing, ear/hair/beard, 3D mesh)
npm run build       # ESM + .d.ts declarations to dist/
npm run bench       # Live latency & throughput benchmark
```

---

## Privacy & Compliance

FitScan Engine is architected for **zero server-side biometric processing**:
- All 478-point landmark inference, millimeter calculations, hair/beard pixel sampling, and WebGL rendering execute strictly in client memory.
- Supports 100% self-hosted WASM and model assets (`wasmBaseUrl`, `modelAssetPath`) with zero third-party telemetry, simplifying **EU GDPR** and **Swiss revDSG (nFADP)** compliance.

---

## Dual Licensing

This project is dual-licensed by **Samir Xhaferi (`samcex`)**:

- **Open Source:** [GNU AGPL v3.0](./LICENSE) — free for open-source projects and evaluation.
- **Commercial License:** Required for proprietary/closed-source web stores, SaaS products, and mobile apps — see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) or contact **samirche22@gmail.com**.

## Third-Party Notices

- Uses [`@mediapipe/tasks-vision`](https://github.com/google-ai-edge/mediapipe) (Google MediaPipe Face Landmarker, licensed under **Apache-2.0**) as a peer dependency for raw 478-point landmark inference. All millimeter calibration, blink-guarded iris scaling, ID-1 card calibration, side-profile depth fusion, 3D ear estimation, on-device hair/beard surface analysis, and 12×10 photorealistic WebGL AR rendering are original to FitScan Engine.
