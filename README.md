# FitScan Engine

**100% on-device, millimeter-accurate 3D facial anthropometry & 60 fps WebGL AR try-on engine in TypeScript.**

[![License: AGPL-3.0 / Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%7C%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6.svg)](https://www.typescriptlang.org/)
[![Zero Cloud Uploads](https://img.shields.io/badge/Privacy-100%25%20On--Device%20(GDPR%20%2F%20Swiss%20revDSG)-10b981.svg)](#privacy--compliance)

> **Live Production Showcase:** Powers [**maskfit.ch**](https://maskfit.ch) — a live 3D facial sizing & photorealistic AR try-on web app built by **Samir Xhaferi (`samcex`)**.

---

## Why FitScan Engine?

Most browser-based AR try-on libraries only paste stickers onto 2D face boxes without real millimeter scale, or upload customer selfies to cloud servers (creating GDPR / Swiss revDSG biometric compliance headaches).

**FitScan Engine** runs **100% locally in the browser** via WebAssembly + WebGL and delivers calibrated millimeter measurements + curved 3D AR rendering:

- **Millimeter-Calibrated 3D Anthropometry:** Extracts **IPD (pupillary distance)**, **bizygomatic face width**, **face height**, **nasal width**, **nasal bridge height & width**, **nose projection**, **under-nose length**, **mouth width**, and **chin profile**.
- **Dual Calibration Pipeline:**
  - **Zero-friction Iris Auto-Scale** anchored to mean human horizontal visible iris diameter (`11.7 mm` HVID) with an eyelid **blink/squint guard** so vertical eyelid compression never inflates `mm/px`.
  - **ISO/IEC 7810 ID-1 Card Calibration (`85.6 mm`)** to lock personal iris diameter & IPD for sub-millimeter precision.
- **Multi-Angle Side-Profile Fusion:** Combines frontal frames with a 24°–78° side turn using the unoccluded near-camera iris anchored to the locked frontal scale, plus **N-frame median aggregation** to reject transient jitter.
- **60 fps WebGL 3×3 Curved Mesh AR Renderer:** Warps transparent PNG/WebP wearable assets onto live 478-point landmarks with 3D yaw/pitch protrusion parallax and a contact drop shadow — with ready-made presets for **Eyewear**, **Ski Goggles**, **Full-Face Masks**, **Half-Masks**, and **Top-Arch Frames**.

---

## Target Verticals

| Vertical | Key Metrics Used |
|---|---|
| **Eyewear & Sunglasses** | IPD (mm), nasal bridge width & height (low vs. high bridge), bizygomatic face width |
| **Ski / Snowboard Goggles** | Brow-to-cheekbone height, nasal bridge profile, face width |
| **Industrial & Medical Respirators** | Bridge-to-chin dip height, nasal width, face width, side-profile bridge height |
| **VR / MR Headsets** | Exact IPD (mm), nasal bridge depth (light-leak check), facial width |
| **CPAP & Sleep Masks** | Full 12-point nasal/oral/chin geometry matrix ([live at maskfit.ch](https://maskfit.ch)) |

---

## Architecture

```text
Camera Stream (Portrait-Aware HD)
        │
        ▼
OnDeviceFaceTracker (MediaPipe 478 Landmarks · Self-Hosted WASM · GPU → CPU fallback)
        │
        ├──▶ analyzeFrame() ──▶ Head Pose (Yaw / Pitch / Roll) + Iris Blink Guard + mm/px Scale
        │         │
        │         ├──▶ calibrateWithCard(85.6mm)   (optional sub-mm personal calibration)
        │         ├──▶ aggregateFrontalSamples()   (N-frame median outlier rejection)
        │         └──▶ extractSideProfileSample() + mergeWithSideProfile() (depth fusion)
        │
        └──▶ WebGLOverlayRenderer (3×3 Curved Mesh + Yaw/Pitch Parallax + Drop Shadow @ 60fps)
```

---

## Quick Start

```ts
import {
  OnDeviceFaceTracker,
  WebGLOverlayRenderer,
  OVERLAY_PRESETS,
  analyzeFrame,
  aggregateFrontalSamples,
} from "@samcex/fitscan-engine";

// 1. Initialize 100% on-device tracker (self-host WASM & model for zero external requests)
const tracker = new OnDeviceFaceTracker({
  wasmBaseUrl: "/wasm",
  modelAssetPath: "/models/face_landmarker.task",
});
const landmarker = await tracker.getVideoLandmarker();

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
    console.log({
      ipdMm: analysis.measurements.interpupillaryDistanceMm,
      faceWidthMm: analysis.measurements.faceWidthMm,
      noseWidthMm: analysis.measurements.noseWidthMm,
      bridgeProfile: analysis.measurements.nasalBridgeProfile,
    });

    // 3. Render live 3D AR try-on overlay at 60fps
    renderer.renderOverlay(
      analysis,
      {
        id: "wayfarer_52",
        imageUrl: "/assets/wayfarer_52.png",
        placement: OVERLAY_PRESETS.EYEWEAR,
      },
      canvasEl.width,
      canvasEl.height
    );
  }
}
```

---

## Development & Tests

```bash
npm install
npm test        # Vitest unit tests (iris scale, mirrored roll, card calibration, blink guard, side fusion)
npm run build   # Strict TypeScript build + .d.ts declaration generation
```

---

## Privacy & Compliance

FitScan Engine is architected for **zero server-side biometric processing**:
- All 478-point landmark inference, millimeter calculations, and WebGL rendering execute strictly in client memory.
- Supports 100% self-hosted WASM and model assets (`wasmBaseUrl`, `modelAssetPath`) with zero third-party telemetry, simplifying **EU GDPR** and **Swiss revDSG (nFADP)** compliance.

---

## Dual Licensing

This project is dual-licensed by **Samir Xhaferi (`samcex`)**:

- **Open Source:** [GNU AGPL v3.0](./LICENSE) — free for open-source projects and evaluation.
- **Commercial License:** Required for proprietary/closed-source web stores, SaaS products, and mobile apps — see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) or contact **samirche22@gmail.com**.

## Third-Party Notices

- Uses [`@mediapipe/tasks-vision`](https://github.com/google-ai-edge/mediapipe) (Google MediaPipe Face Landmarker, licensed under **Apache-2.0**) as a peer dependency for raw 478-point landmark inference. All millimeter calibration, blink-guarded iris scaling, ID-1 card calibration, side-profile depth fusion, and WebGL 3D overlay rendering are original to FitScan Engine.
