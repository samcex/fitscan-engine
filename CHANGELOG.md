# Changelog

All notable changes to `@samcex/fitscan-engine` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-07

### Added
- **3D Ear & Sunglass Temple-Arm Estimator (`earEstimator`)**: Projects 3D `topHelix`, `tragus`, and `lobe` anchors with yaw-aware visibility, millimeter hinge-to-ear temple arm length (`135 / 140 / 145 / 150 mm`), vertical ear-height offset for pantoscopic tilt, and 3-point AR temple-arm paths.
- **On-Device Hair & Beard/Stubble Surface Analyzer (`surfaceAnalyzer`)**: Zero-extra-model pixel-patch computer vision on `ImageData` detecting `CLEAN_SHAVEN`, `STUBBLE`, `SHORT_BEARD`, and `FULL_BEARD` (including light/grey beards via multi-scale local texture energy + YCbCr chroma + luminance contrast), mustache presence, mask/respirator `sealImpactScore`, forehead bangs coverage, and left/right ear hair occlusion.
- **Photorealistic 12×10 Curved WebGL Mesh (`realisticFitMesh` & `webglOverlayRenderer`)**: Upgraded from 3×3 to 12×10 (`143` vertices, `240` triangles) with 1:1 physical millimeter scaling (`physicalWidthMm / mmPerPx`), far-side cheek/head silhouette occlusion masking, ambient room-lighting tint, and Fresnel specular shading.

## [1.1.0] - 2026-12-07

### Added
- **One-Euro Filter Smoother**: Adaptive velocity-dependent low-pass filter (`OneEuroFilter` / `PoseSmoother`) to eliminate high-frequency MediaPipe landmark jitter while preserving crisp responsiveness during rapid head turns.
- **ScanSession State Machine**: Guided multi-phase capture orchestrator (`IDLE` → `FRONT_CAPTURE` → `SIDE_PROFILE_CAPTURE` → `COMPLETE`) with progress tracking, confidence gating, wobble decay, locked frontal scale, and automatic frontal + side-profile fusion.
- **Vertical Sizing Presets**: Declarative sizing & fit-recommendation presets tailored for **eyewear**, **ski goggles**, **respirators / masks**, and **VR / MR headsets**.
- **Facial Symmetry & Expanded Anthropometry**: Additional biometric indices including left/right facial symmetry scoring, jaw/temple proportions, and extended bridge/projection descriptors.
- **WebGL Context-Loss Resilience**: Graceful `webglcontextlost` / `webglcontextrestored` handling and automatic shader/buffer/texture recovery in `WebGLOverlayRenderer`.
- **Developer Experience & Verification**:
  - GitHub Actions CI pipeline (`.github/workflows/ci.yml`) testing Node 20 and Node 22 with `typecheck`, `test`, and `build`.
  - Performance benchmark suite (`scripts/benchmark.mjs`) measuring mean, p50, p95, p99 latency and throughput (FPS).
  - Zero-build interactive **Synthetic 3D Face Sandbox** browser demo (`demo/index.html`) with real-time 478-point wireframe rendering, pose/anthropometry sliders, and blink-guard simulation.

## [1.0.0] - 2026-12-07

### Added
- **Core 3D Facial Anthropometry Engine (`faceGeometryEngine`)**:
  - Millimeter-calibrated 3D facial measurements (`analyzeFrame`) derived 100% on-device from MediaPipe 478-point landmarks.
  - Automatic horizontal visible iris diameter (HVID, 11.7 mm) + IPD scale estimation with built-in **blink/squint guard**.
  - **ISO/IEC 7810 ID-1 Card Calibration** (`calibrateWithCard`) for personalized iris diameter and IPD anchoring (85.6 mm standard).
  - **Side-Profile Depth Fusion** (`extractSideProfileSample`, `mergeWithSideProfile`) for accurate nasal bridge height, nose projection, under-nose length, and chin profile classification during 24°–78° head turns.
  - **Robust Multi-Frame Aggregation** (`aggregateFrontalSamples`) using per-metric median filtering to reject transient jitter and outliers.
  - Mirrored front-camera roll-angle handling and live UX framing guidance.
- **Canonical 478-Point Landmark Topology (`landmarks`)**: Landmark constants (`LM`), face oval contour, holographic triangulation mesh, eyes, lips, and nose ridge topology.
- **On-Device MediaPipe Wrapper (`OnDeviceFaceTracker`)**: Privacy-first browser tracker with automatic GPU → CPU delegate fallback and self-hostable WASM/model paths.
- **WebGL 3D AR Overlay Renderer (`WebGLOverlayRenderer`)**: Real-time 3D mesh warping for transparent PNG/WebP eyewear, goggles, respirators, and headsets anchored to facial landmarks.
- **Dual Licensing**: Open-source `AGPL-3.0-or-later` and commercial licensing (`COMMERCIAL_LICENSE.md`).
