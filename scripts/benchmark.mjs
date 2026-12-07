#!/usr/bin/env node
/**
 * FitScan Engine Performance Benchmark
 *
 * Benchmarks core on-device 3D facial anthropometry routines using a realistic
 * synthetic 478-landmark face mesh (no camera or WASM required).
 *
 * Usage:
 *   npm run build && node scripts/benchmark.mjs
 */

import { performance } from "node:perf_hooks";
import {
  analyzeFrame,
  calibrateWithCard,
  extractSideProfileSample,
  mergeWithSideProfile,
  aggregateFrontalSamples,
  LM,
} from "../dist/index.js";

const FRAME_WIDTH = 1280;
const FRAME_HEIGHT = 720;
const WARMUP_ITERS = 500;
const ANALYZE_ITERS = 10_000;
const PIPELINE_ITERS = 2_000;

/**
 * Generates a realistic synthetic 478-landmark face in normalized [0..1] coordinates.
 */
function createSyntheticFace({
  pxPerMm = 3.2,
  irisMm = 11.7,
  ipdMm = 63.5,
  noseWidthMm = 38.5,
  bridgeToChinDipMm = 93.0,
  mouthWidthMm = 51.0,
  faceWidthMm = 140.0,
  nasalBridgeHeightMm = 10.5,
  yawDeg = 0,
} = {}) {
  const pts = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));

  const yawRad = (yawDeg * Math.PI) / 180;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);

  const setPt = (idx, xMm, yMm, zMm = 0) => {
    // Rotate around Y axis (positive zMm = protruding toward camera)
    const rx = xMm * cosY + zMm * sinY;
    const rz = -xMm * sinY + zMm * cosY;
    pts[idx] = {
      x: 0.5 + (rx * pxPerMm) / FRAME_WIDTH,
      y: 0.46 + (yMm * pxPerMm) / FRAME_HEIGHT,
      z: -(rz * pxPerMm) / FRAME_WIDTH,
    };
  };

  const halfIpd = ipdMm / 2;
  const ir = irisMm / 2;

  // Left iris (468..472)
  setPt(LM.LEFT_IRIS_CENTER, -halfIpd, 0, 2);
  setPt(LM.LEFT_IRIS_LEFT, -halfIpd - ir, 0, 2);
  setPt(LM.LEFT_IRIS_RIGHT, -halfIpd + ir, 0, 2);
  setPt(LM.LEFT_IRIS_TOP, -halfIpd, -ir, 2);
  setPt(LM.LEFT_IRIS_BOTTOM, -halfIpd, ir, 2);

  // Right iris (473..477)
  setPt(LM.RIGHT_IRIS_CENTER, halfIpd, 0, 2);
  setPt(LM.RIGHT_IRIS_LEFT, halfIpd - ir, 0, 2);
  setPt(LM.RIGHT_IRIS_RIGHT, halfIpd + ir, 0, 2);
  setPt(LM.RIGHT_IRIS_TOP, halfIpd, -ir, 2);
  setPt(LM.RIGHT_IRIS_BOTTOM, halfIpd, ir, 2);

  // Eye corners
  setPt(LM.LEFT_EYE_OUTER, -halfIpd - 14, 0, -2);
  setPt(LM.LEFT_EYE_INNER, -halfIpd + 14, 0, 0);
  setPt(LM.RIGHT_EYE_INNER, halfIpd - 14, 0, 0);
  setPt(LM.RIGHT_EYE_OUTER, halfIpd + 14, 0, -2);

  // Nose & bridge
  setPt(LM.FOREHEAD_TOP, 0, -72, -10);
  setPt(LM.GLABELLA, 0, -14, 6);
  setPt(LM.NASION_BRIDGE, 0, 0, nasalBridgeHeightMm);
  setPt(LM.UPPER_BRIDGE, 0, 8, nasalBridgeHeightMm);
  setPt(LM.MID_BRIDGE, 0, 22, nasalBridgeHeightMm + 4);
  setPt(LM.NOSE_TIP, 0, 46, 22);
  setPt(LM.SUBNASALE, 0, 52, 4);
  setPt(LM.LEFT_ALARE, -noseWidthMm / 2, 50, 2);
  setPt(LM.RIGHT_ALARE, noseWidthMm / 2, 50, 2);
  setPt(LM.LEFT_NOSTRIL_RIM, -noseWidthMm / 2 + 1, 51, 3);
  setPt(LM.RIGHT_NOSTRIL_RIM, noseWidthMm / 2 - 1, 51, 3);
  setPt(LM.LEFT_BRIDGE_WALL, -9.5, 6, 4);
  setPt(LM.RIGHT_BRIDGE_WALL, 9.5, 6, 4);

  // Mouth & chin
  setPt(LM.MOUTH_LEFT, -mouthWidthMm / 2, 74, -2);
  setPt(LM.MOUTH_RIGHT, mouthWidthMm / 2, 74, -2);
  setPt(LM.UPPER_LIP_TOP, 0, 66, 6);
  setPt(LM.UPPER_LIP_CENTER, 0, 72, 7);
  setPt(LM.LOWER_LIP_CENTER, 0, 75, 7);
  setPt(LM.LOWER_LIP_BOTTOM, 0, 81, 5);
  setPt(LM.MENTOLABIAL_DIP, 0, bridgeToChinDipMm, 2);
  setPt(LM.CHIN_PROMINENCE, 0, bridgeToChinDipMm + 10, 6);
  setPt(LM.CHIN_BOTTOM, 0, bridgeToChinDipMm + 24, -4);

  // Cheeks, temples, jaw
  setPt(LM.FACE_LEFT_CHEEK, -faceWidthMm / 2, 18, -28);
  setPt(LM.FACE_RIGHT_CHEEK, faceWidthMm / 2, 18, -28);
  setPt(LM.TEMPLE_LEFT, -faceWidthMm / 2 + 4, -22, -26);
  setPt(LM.TEMPLE_RIGHT, faceWidthMm / 2 - 4, -22, -26);
  setPt(LM.JAW_LEFT, -faceWidthMm * 0.42, 78, -24);
  setPt(LM.JAW_RIGHT, faceWidthMm * 0.42, 78, -24);

  return pts;
}

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

function runBench(name, iterations, fn) {
  for (let i = 0; i < WARMUP_ITERS; i++) {
    fn(i);
  }

  const samplesMs = new Float64Array(iterations);
  const totalStart = performance.now();
  for (let i = 0; i < iterations; i++) {
    const t0 = performance.now();
    fn(i);
    samplesMs[i] = performance.now() - t0;
  }
  const totalMs = performance.now() - totalStart;

  const sorted = Array.from(samplesMs).sort((a, b) => a - b);
  const meanMs = totalMs / iterations;
  const p50Ms = percentile(sorted, 50);
  const p95Ms = percentile(sorted, 95);
  const p99Ms = percentile(sorted, 99);
  const fps = 1000 / meanMs;

  return { name, iterations, meanMs, p50Ms, p95Ms, p99Ms, fps };
}

function padLeft(str, len) {
  return String(str).padStart(len, " ");
}

function padRight(str, len) {
  return String(str).padEnd(len, " ");
}

function printTable(results) {
  const cols = [
    { key: "name", label: "Benchmark", width: 38, align: "left" },
    { key: "iterations", label: "Iters", width: 8, align: "right" },
    { key: "meanMs", label: "Mean (ms)", width: 11, align: "right" },
    { key: "p50Ms", label: "p50 (ms)", width: 10, align: "right" },
    { key: "p95Ms", label: "p95 (ms)", width: 10, align: "right" },
    { key: "p99Ms", label: "p99 (ms)", width: 10, align: "right" },
    { key: "fps", label: "Throughput", width: 15, align: "right" },
  ];

  const sep = "+" + cols.map((c) => "-".repeat(c.width + 2)).join("+") + "+";
  const header =
    "|" +
    cols
      .map((c) => " " + (c.align === "left" ? padRight(c.label, c.width) : padLeft(c.label, c.width)) + " ")
      .join("|") +
    "|";

  console.log("");
  console.log("FitScan Engine Benchmark Suite");
  console.log(`Node ${process.version} | ${process.platform}/${process.arch} | Frame ${FRAME_WIDTH}x${FRAME_HEIGHT} | Warm-up: ${WARMUP_ITERS} iters`);
  console.log(sep);
  console.log(header);
  console.log(sep);

  for (const r of results) {
    const formatted = {
      name: r.name,
      iterations: r.iterations.toLocaleString("en-US"),
      meanMs: r.meanMs.toFixed(4),
      p50Ms: r.p50Ms.toFixed(4),
      p95Ms: r.p95Ms.toFixed(4),
      p99Ms: r.p99Ms.toFixed(4),
      fps: `${Math.round(r.fps).toLocaleString("en-US")} fps`,
    };
    const row =
      "|" +
      cols
        .map((c) => {
          const val = formatted[c.key];
          return " " + (c.align === "left" ? padRight(val, c.width) : padLeft(val, c.width)) + " ";
        })
        .join("|") +
      "|";
    console.log(row);
  }
  console.log(sep);
  console.log("");
}

// Prepare synthetic fixtures
const frontalLandmarks = createSyntheticFace({ yawDeg: 0 });
const sideLandmarks = createSyntheticFace({ yawDeg: 45 });

const baseAnalysis = analyzeFrame(frontalLandmarks, FRAME_WIDTH, FRAME_HEIGHT);
if (!baseAnalysis) {
  throw new Error("Failed to analyze synthetic frontal face.");
}
const sideAnalysis = analyzeFrame(sideLandmarks, FRAME_WIDTH, FRAME_HEIGHT);
if (!sideAnalysis) {
  throw new Error("Failed to analyze synthetic side-profile face.");
}

// 15-frame frontal buffer & 8-frame side buffer for aggregation/fusion benchmarks
const frontalSampleBuffer = Array.from({ length: 15 }, (_, i) => ({
  ...baseAnalysis.measurements,
  noseWidthMm: baseAnalysis.measurements.noseWidthMm + ((i % 3) - 1) * 0.2,
  faceWidthMm: baseAnalysis.measurements.faceWidthMm + ((i % 5) - 2) * 0.3,
}));

const sideSampleBuffer = Array.from({ length: 8 }, () =>
  extractSideProfileSample(sideAnalysis, baseAnalysis.mmPerPx)
);

const results = [
  runBench("analyzeFrame (478 landmarks)", ANALYZE_ITERS, () => {
    analyzeFrame(frontalLandmarks, FRAME_WIDTH, FRAME_HEIGHT);
  }),
  runBench("extractSideProfileSample + aggregate", PIPELINE_ITERS, () => {
    const sample = extractSideProfileSample(sideAnalysis, baseAnalysis.mmPerPx);
    const agg = aggregateFrontalSamples(frontalSampleBuffer);
    mergeWithSideProfile(agg, [...sideSampleBuffer, sample]);
  }),
  runBench("calibrateWithCard (85.6mm ID-1)", PIPELINE_ITERS, () => {
    calibrateWithCard(85.6 * 3.2, baseAnalysis);
  }),
];

printTable(results);
