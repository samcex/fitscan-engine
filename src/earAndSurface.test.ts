import { describe, expect, it } from "vitest";
import { analyzeFrame } from "./faceGeometryEngine.js";
import { LM } from "./landmarks.js";
import { estimateEarGeometry } from "./earEstimator.js";
import { analyzeFacialSurface, type ImageDataLike } from "./surfaceAnalyzer.js";
import type { LiveFaceAnalysis, Point3D } from "./types.js";

/**
 * Creates a realistic 478-point frontal synthetic face mesh scaled to a given face width
 * and optional ear vertical offset (in normalized image units; negative = higher ears).
 */
function buildSyntheticLandmarks(opts?: {
  faceWidthScale?: number;
  earYOffset?: number;
  yawShiftX?: number;
}): Point3D[] {
  const s = opts?.faceWidthScale ?? 1.0;
  const earDy = opts?.earYOffset ?? 0;
  const yawShift = opts?.yawShiftX ?? 0;

  const lm: Point3D[] = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));

  const set = (idx: number, x: number, y: number, z = 0) => {
    lm[idx] = { x, y, z };
  };

  // Scale horizontal offsets around center x = 0.5
  const hx = (dx: number) => 0.5 + dx * s;

  // Midline
  set(LM.FOREHEAD_TOP, 0.5, 0.18, 0.02);
  set(LM.GLABELLA, 0.5, 0.30, -0.02);
  set(LM.NASION_BRIDGE, 0.5, 0.35, -0.03);
  set(LM.UPPER_BRIDGE, 0.5, 0.39, -0.055);
  set(LM.MID_BRIDGE, 0.5, 0.44, -0.075);
  set(LM.NOSE_TIP, 0.5 + yawShift, 0.52, -0.11);
  set(LM.SUBNASALE, 0.5 + yawShift * 0.4, 0.56, -0.05);

  // Nose width
  set(LM.LEFT_ALARE, hx(-0.045), 0.54, -0.04);
  set(LM.RIGHT_ALARE, hx(0.045), 0.54, -0.04);
  set(LM.LEFT_NOSTRIL_RIM, hx(-0.042), 0.545, -0.045);
  set(LM.RIGHT_NOSTRIL_RIM, hx(0.042), 0.545, -0.045);
  set(LM.LEFT_BRIDGE_WALL, hx(-0.024), 0.39, -0.03);
  set(LM.RIGHT_BRIDGE_WALL, hx(0.024), 0.39, -0.03);

  // Eyes
  set(LM.LEFT_EYE_OUTER, hx(-0.135), 0.39, 0.0);
  set(LM.LEFT_EYE_INNER, hx(-0.045), 0.39, -0.015);
  set(LM.RIGHT_EYE_INNER, hx(0.045), 0.39, -0.015);
  set(LM.RIGHT_EYE_OUTER, hx(0.135), 0.39, 0.0);

  // Irises: human IPD/HVID ratio is ~5.38 (63mm / 11.7mm).
  // With IPD = 0.21 * 640 = 134.4px and iris diameter = 0.039 * 640 = 24.96px (ratio = 5.38),
  // mmPerPx = 11.7 / 24.96 = 0.469, and cheek span 0.47 * s * 640 * 0.469 = 141 * s mm!
  const irisR = 0.0195;
  const irisRy = irisR * (640 / 480);
  const setIris = (centerIdx: number, rIdx: number, tIdx: number, lIdx: number, bIdx: number, cx: number, cy: number) => {
    set(centerIdx, cx, cy, -0.01);
    set(rIdx, cx + irisR, cy, -0.01);
    set(lIdx, cx - irisR, cy, -0.01);
    set(tIdx, cx, cy - irisRy, -0.01);
    set(bIdx, cx, cy + irisRy, -0.01);
  };
  const eyeCenterOffset = 0.105 * (0.65 + 0.35 * s);
  setIris(LM.LEFT_IRIS_CENTER, LM.LEFT_IRIS_RIGHT, LM.LEFT_IRIS_TOP, LM.LEFT_IRIS_LEFT, LM.LEFT_IRIS_BOTTOM, 0.5 - eyeCenterOffset, 0.39);
  setIris(LM.RIGHT_IRIS_CENTER, LM.RIGHT_IRIS_RIGHT, LM.RIGHT_IRIS_TOP, LM.RIGHT_IRIS_LEFT, LM.RIGHT_IRIS_BOTTOM, 0.5 + eyeCenterOffset, 0.39);

  // Mouth & Chin
  set(LM.UPPER_LIP_TOP, 0.5, 0.62, -0.04);
  set(LM.UPPER_LIP_CENTER, 0.5, 0.64, -0.04);
  set(LM.LOWER_LIP_CENTER, 0.5, 0.66, -0.04);
  set(LM.LOWER_LIP_BOTTOM, 0.5, 0.68, -0.035);
  set(LM.MOUTH_LEFT, hx(-0.09), 0.645, -0.02);
  set(LM.MOUTH_RIGHT, hx(0.09), 0.645, -0.02);
  set(LM.MENTOLABIAL_DIP, 0.5, 0.72, -0.02);
  set(LM.CHIN_PROMINENCE, 0.5, 0.78, -0.03);
  set(LM.CHIN_BOTTOM, 0.5, 0.84, -0.01);

  // Temples, Cheeks, Pre-auricular contour & Jaw
  set(LM.TEMPLE_LEFT, hx(-0.23), 0.39 + earDy, 0.08);
  set(LM.TEMPLE_RIGHT, hx(0.23), 0.39 + earDy, 0.08);
  set(162, hx(-0.225), 0.35 + earDy, 0.07); // upper pre-auricular left
  set(389, hx(0.225), 0.35 + earDy, 0.07);  // upper pre-auricular right
  set(LM.FACE_LEFT_CHEEK, hx(-0.235), 0.48 + earDy, 0.09);
  set(LM.FACE_RIGHT_CHEEK, hx(0.235), 0.48 + earDy, 0.09);
  set(93, hx(-0.225), 0.56 + earDy, 0.09);  // lower pre-auricular left
  set(323, hx(0.225), 0.56 + earDy, 0.09);  // lower pre-auricular right
  set(LM.JAW_LEFT, hx(-0.18), 0.73, 0.06);
  set(LM.JAW_RIGHT, hx(0.18), 0.73, 0.06);

  return lm;
}

function makeAnalysis(opts?: {
  faceWidthScale?: number;
  earYOffset?: number;
  yawDeg?: number;
  pitchDeg?: number;
  rollDeg?: number;
  width?: number;
  height?: number;
}): LiveFaceAnalysis {
  const width = opts?.width ?? 640;
  const height = opts?.height ?? 480;
  const lm = buildSyntheticLandmarks({
    faceWidthScale: opts?.faceWidthScale,
    earYOffset: opts?.earYOffset,
  });
  const base = analyzeFrame(lm, width, height);
  if (!base) throw new Error("Failed to construct synthetic LiveFaceAnalysis");
  if (opts?.yawDeg !== undefined || opts?.pitchDeg !== undefined || opts?.rollDeg !== undefined) {
    return {
      ...base,
      headPose: {
        ...base.headPose,
        yawDeg: opts?.yawDeg ?? base.headPose.yawDeg,
        pitchDeg: opts?.pitchDeg ?? base.headPose.pitchDeg,
        rollDeg: opts?.rollDeg ?? base.headPose.rollDeg,
      },
    };
  }
  return base;
}

/** Deterministic fast PRNG for reproducible synthetic textures. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Creates a synthetic RGBA face image filled with uniform smooth skin tone. */
function createSkinImage(
  width: number,
  height: number,
  skinRgb: [number, number, number] = [205, 162, 134]
): ImageDataLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const idx = i * 4;
    data[idx] = skinRgb[0];
    data[idx + 1] = skinRgb[1];
    data[idx + 2] = skinRgb[2];
    data[idx + 3] = 255;
  }
  return { data, width, height };
}

/** Paints a rectangular region (normalized coords) with a pixel generator. */
function paintNormRect(
  img: ImageDataLike,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  pixelFn: (x: number, y: number) => [number, number, number]
): void {
  const ix0 = Math.max(0, Math.floor(x0 * img.width));
  const ix1 = Math.min(img.width - 1, Math.ceil(x1 * img.width));
  const iy0 = Math.max(0, Math.floor(y0 * img.height));
  const iy1 = Math.min(img.height - 1, Math.ceil(y1 * img.height));
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      const [r, g, b] = pixelFn(x, y);
      const idx = (y * img.width + x) * 4;
      img.data[idx] = Math.max(0, Math.min(255, Math.round(r)));
      img.data[idx + 1] = Math.max(0, Math.min(255, Math.round(g)));
      img.data[idx + 2] = Math.max(0, Math.min(255, Math.round(b)));
      img.data[idx + 3] = 255;
    }
  }
}

describe("earEstimator — 3D Ear & Sunglass Temple-Arm Estimator", () => {
  it("estimates symmetric high-visibility 3D ear anchors and AR temple paths on a frontal face", () => {
    const analysis = makeAnalysis({ yawDeg: 0 });
    const res = estimateEarGeometry(analysis);

    expect(res.leftEar.visibility).toBeGreaterThanOrEqual(0.85);
    expect(res.leftEar.visibility).toBeLessThanOrEqual(1.0);
    expect(res.rightEar.visibility).toBeGreaterThanOrEqual(0.85);
    expect(res.rightEar.visibility).toBeLessThanOrEqual(1.0);
    expect(Math.abs(res.leftTempleArmMm - res.rightTempleArmMm)).toBeLessThan(1.5);
    expect(res.templeArmLengthMm).toBeGreaterThanOrEqual(122);
    expect(res.templeArmLengthMm).toBeLessThanOrEqual(162);
    expect([135, 140, 145, 150]).toContain(res.recommendedTempleSpecMm);

    // Anatomical vertical ordering: topHelix above tragus above lobe
    expect(res.leftEar.tragus.y).toBeGreaterThan(res.leftEar.topHelix.y);
    expect(res.leftEar.lobe.y).toBeGreaterThan(res.leftEar.tragus.y);
    expect(res.rightEar.tragus.y).toBeGreaterThan(res.rightEar.topHelix.y);
    expect(res.rightEar.lobe.y).toBeGreaterThan(res.rightEar.tragus.y);

    // Ear topHelix should project posteriorly behind the pre-auricular temple (larger z)
    expect(res.leftEar.topHelix.z).toBeGreaterThan(analysis.landmarks[LM.TEMPLE_LEFT].z);
    expect(res.rightEar.topHelix.z).toBeGreaterThan(analysis.landmarks[LM.TEMPLE_RIGHT].z);

    // 3-point AR temple arm paths end at topHelix and start anterior to outer eye
    expect(res.sunglassTemplePathLeft).toHaveLength(3);
    expect(res.sunglassTemplePathRight).toHaveLength(3);
    expect(res.sunglassTemplePathLeft[2]).toEqual(res.leftEar.topHelix);
    expect(res.sunglassTemplePathRight[2]).toEqual(res.rightEar.topHelix);
    expect(res.sunglassTemplePathLeft[0].z).toBeLessThan(res.sunglassTemplePathLeft[2].z);
    expect(res.sunglassTemplePathRight[0].z).toBeLessThan(res.sunglassTemplePathRight[2].z);
  });

  it("compensates for +45° right head turn (left ear near-camera, right ear occluded)", () => {
    const analysis = makeAnalysis({ yawDeg: 45 });
    const res = estimateEarGeometry(analysis);

    expect(res.leftEar.visibility).toBeGreaterThanOrEqual(0.95);
    expect(res.rightEar.visibility).toBeLessThan(0.40);
    expect(res.leftEar.confidence).toBeGreaterThan(res.rightEar.confidence);
  });

  it("compensates for -45° left head turn (right ear near-camera, left ear occluded)", () => {
    const analysis = makeAnalysis({ yawDeg: -45 });
    const res = estimateEarGeometry(analysis);

    expect(res.rightEar.visibility).toBeGreaterThanOrEqual(0.95);
    expect(res.leftEar.visibility).toBeLessThan(0.40);
    expect(res.rightEar.confidence).toBeGreaterThan(res.leftEar.confidence);
  });

  it("maps narrow, medium, and wide faces across standard 135/140/145/150 mm optical temple specs", () => {
    const narrow = estimateEarGeometry(makeAnalysis({ faceWidthScale: 0.88 }));
    const mediumNarrow = estimateEarGeometry(makeAnalysis({ faceWidthScale: 0.97 }));
    const mediumWide = estimateEarGeometry(makeAnalysis({ faceWidthScale: 1.01 }));
    const wide = estimateEarGeometry(makeAnalysis({ faceWidthScale: 1.12 }));

    expect(narrow.templeArmLengthMm).toBeLessThan(mediumNarrow.templeArmLengthMm);
    expect(mediumNarrow.templeArmLengthMm).toBeLessThan(mediumWide.templeArmLengthMm);
    expect(mediumWide.templeArmLengthMm).toBeLessThan(wide.templeArmLengthMm);

    expect(narrow.recommendedTempleSpecMm).toBe(135);
    expect(mediumNarrow.recommendedTempleSpecMm).toBe(140);
    expect(mediumWide.recommendedTempleSpecMm).toBe(145);
    expect(wide.recommendedTempleSpecMm).toBe(150);
  });

  it("detects positive ear height offset for high ears and negative for low ears", () => {
    const highEars = estimateEarGeometry(makeAnalysis({ earYOffset: -0.045 }));
    const lowEars = estimateEarGeometry(makeAnalysis({ earYOffset: 0.045 }));

    expect(highEars.earHeightOffsetMm).toBeGreaterThan(5);
    expect(lowEars.earHeightOffsetMm).toBeLessThan(-5);
    expect(highEars.earHeightOffsetMm).toBeGreaterThan(lowEars.earHeightOffsetMm);
  });

  it("cleanly reduces ear confidence when earHairOcclusion is high", () => {
    const analysis = makeAnalysis({ yawDeg: 0 });
    const clear = estimateEarGeometry(analysis, { left: 0, right: 0 });
    const occludedLeft = estimateEarGeometry(analysis, { left: 0.9, right: 0 });

    expect(occludedLeft.leftEar.confidence).toBeLessThan(clear.leftEar.confidence * 0.55);
    expect(occludedLeft.rightEar.confidence).toBeCloseTo(clear.rightEar.confidence, 3);
  });
});

describe("surfaceAnalyzer — On-Device Hair & Beard/Stubble Pixel Analyzer", () => {
  const skinRgb: [number, number, number] = [205, 162, 134];

  it("classifies clean-shaven smooth skin with clear forehead and clear ears", () => {
    const analysis = makeAnalysis();
    const img = createSkinImage(640, 480, skinRgb);
    const res = analyzeFacialSurface(img, analysis);

    expect(res.skinBaselineRgb).toEqual(skinRgb);
    expect(res.facialHair.level).toBe("CLEAN_SHAVEN");
    expect(res.facialHair.hasMustache).toBe(false);
    expect(res.facialHair.overallDensity).toBeLessThan(0.15);
    expect(res.facialHair.sealImpactScore).toBeLessThan(15);
    expect(res.facialHair.confidence).toBeGreaterThan(0.7);

    expect(res.hair.foreheadCoverage).toBe("CLEAR_FOREHEAD");
    expect(res.hair.leftEarHairOcclusion).toBeLessThan(0.15);
    expect(res.hair.rightEarHairOcclusion).toBeLessThan(0.15);
    expect(res.hair.confidence).toBeGreaterThan(0.7);
  });

  it("detects light textured stubble on chin and jaw as STUBBLE", () => {
    const analysis = makeAnalysis();
    const img = createSkinImage(640, 480, skinRgb);
    const rng = mulberry32(42);

    // Paint light salt-and-pepper stubble over chin & jaw
    const stubblePixel = (): [number, number, number] => {
      const isFleck = rng() < 0.35;
      if (isFleck) {
        return [skinRgb[0] - 48, skinRgb[1] - 42, skinRgb[2] - 38];
      }
      return [skinRgb[0] - 8, skinRgb[1] - 7, skinRgb[2] - 6];
    };

    paintNormRect(img, 0.42, 0.70, 0.58, 0.85, stubblePixel); // chin
    paintNormRect(img, 0.25, 0.64, 0.42, 0.82, stubblePixel); // left jaw
    paintNormRect(img, 0.58, 0.64, 0.75, 0.82, stubblePixel); // right jaw

    const res = analyzeFacialSurface(img, analysis);
    expect(res.facialHair.level).toBe("STUBBLE");
    expect(res.facialHair.chinDensity).toBeGreaterThan(0.16);
    expect(res.facialHair.jawDensity).toBeGreaterThan(0.16);
    expect(res.facialHair.sealImpactScore).toBeGreaterThanOrEqual(18);
    expect(res.facialHair.sealImpactScore).toBeLessThan(55);
  });

  it("detects mustache-only dark/textured upper lip with hasMustache=true", () => {
    const analysis = makeAnalysis();
    const img = createSkinImage(640, 480, skinRgb);
    const rng = mulberry32(101);

    // Paint dark textured mustache strictly between subnasale (0.56) and upper lip (0.62)
    paintNormRect(img, 0.40, 0.555, 0.60, 0.625, () => {
      const jitter = (rng() - 0.5) * 30;
      return [52 + jitter, 40 + jitter, 34 + jitter];
    });

    const res = analyzeFacialSurface(img, analysis);
    expect(res.facialHair.hasMustache).toBe(true);
    expect(res.facialHair.mustacheDensity).toBeGreaterThan(0.6);
    expect(res.facialHair.chinDensity).toBeLessThan(0.15);
    expect(res.facialHair.jawDensity).toBeLessThan(0.15);
  });

  it("detects dense full dark beard as FULL_BEARD with high sealImpactScore", () => {
    const analysis = makeAnalysis();
    const img = createSkinImage(640, 480, skinRgb);
    const rng = mulberry32(7);

    const beardPixel = (): [number, number, number] => {
      const jitter = (rng() - 0.5) * 28;
      return [42 + jitter, 34 + jitter, 28 + jitter];
    };

    paintNormRect(img, 0.40, 0.555, 0.60, 0.625, beardPixel); // mustache
    paintNormRect(img, 0.24, 0.64, 0.76, 0.86, beardPixel);   // full chin + bilateral jaw

    const res = analyzeFacialSurface(img, analysis);
    expect(res.facialHair.level).toBe("FULL_BEARD");
    expect(res.facialHair.hasMustache).toBe(true);
    expect(res.facialHair.overallDensity).toBeGreaterThan(0.7);
    expect(res.facialHair.sealImpactScore).toBeGreaterThanOrEqual(70);
  });

  it("detects a light/grey high-texture beard (mean luminance close to skin) via texture energy", () => {
    const analysis = makeAnalysis();
    const img = createSkinImage(640, 480, skinRgb);
    const rng = mulberry32(999);

    // Skin luminance is ~172. Generate salt-and-pepper grey/blonde hair strands whose
    // average luminance matches skin (~172) but with strong strand-to-strand high-frequency variance.
    const greyBeardPixel = (x: number, y: number): [number, number, number] => {
      const strand = ((x + y) % 2 === 0 ? 1 : -1) * (34 + rng() * 14);
      const v = 172 + strand;
      return [v, v, v];
    };

    paintNormRect(img, 0.24, 0.64, 0.76, 0.86, greyBeardPixel);

    const res = analyzeFacialSurface(img, analysis);
    expect(["SHORT_BEARD", "FULL_BEARD"]).toContain(res.facialHair.level);
    expect(res.facialHair.chinDensity).toBeGreaterThan(0.45);
    expect(res.facialHair.jawDensity).toBeGreaterThan(0.45);
  });

  it("detects forehead bangs (partial & heavy) and left/right ear hair occlusion", () => {
    const analysis = makeAnalysis();
    const rng = mulberry32(303);

    const hairPixel = (): [number, number, number] => {
      const jitter = (rng() - 0.5) * 24;
      return [38 + jitter, 30 + jitter, 24 + jitter];
    };

    // Case 1: Heavy forehead hair + hair covering both ear corridors
    const heavyImg = createSkinImage(640, 480, skinRgb);
    paintNormRect(heavyImg, 0.30, 0.14, 0.70, 0.26, hairPixel); // heavy bangs
    paintNormRect(heavyImg, 0.18, 0.32, 0.30, 0.56, hairPixel); // left ear corridor
    paintNormRect(heavyImg, 0.70, 0.32, 0.82, 0.56, hairPixel); // right ear corridor

    const heavyRes = analyzeFacialSurface(heavyImg, analysis);
    expect(heavyRes.hair.foreheadCoverage).toBe("HEAVY_FOREHEAD_HAIR");
    expect(heavyRes.hair.foreheadHairDensity).toBeGreaterThan(0.55);
    expect(heavyRes.hair.leftEarHairOcclusion).toBeGreaterThan(0.55);
    expect(heavyRes.hair.rightEarHairOcclusion).toBeGreaterThan(0.55);
    expect(heavyRes.hair.estimatedHairLuminance).toBeLessThan(80);

    // Case 2: Partial bangs (covering ~40% of the forehead band)
    const partialImg = createSkinImage(640, 480, skinRgb);
    paintNormRect(partialImg, 0.30, 0.14, 0.46, 0.25, hairPixel);

    const partialRes = analyzeFacialSurface(partialImg, analysis);
    expect(partialRes.hair.foreheadCoverage).toBe("PARTIAL_BANGS");
    expect(partialRes.hair.foreheadHairDensity).toBeGreaterThanOrEqual(0.22);
    expect(partialRes.hair.foreheadHairDensity).toBeLessThan(0.55);
  });

  it("handles out-of-frame landmarks and invalid image buffers defensively without throwing or NaN", () => {
    const analysis = makeAnalysis();
    const shiftedLandmarks = analysis.landmarks.map((p) => ({
      x: p.x + 1.5, // completely out of frame
      y: p.y - 1.5,
      z: p.z,
    }));
    const outOfFrameAnalysis: LiveFaceAnalysis = {
      ...analysis,
      landmarks: shiftedLandmarks,
    };

    const img = createSkinImage(320, 240, skinRgb);
    const outRes = analyzeFacialSurface(img, outOfFrameAnalysis);
    expect(Number.isNaN(outRes.facialHair.overallDensity)).toBe(false);
    expect(Number.isNaN(outRes.hair.foreheadHairDensity)).toBe(false);
    expect(outRes.facialHair.confidence).toBe(0);

    const emptyImg: ImageDataLike = { data: new Uint8ClampedArray(0), width: 0, height: 0 };
    const emptyRes = analyzeFacialSurface(emptyImg, analysis);
    expect(emptyRes.facialHair.level).toBe("CLEAN_SHAVEN");
    expect(emptyRes.facialHair.confidence).toBe(0);
    expect(emptyRes.hair.confidence).toBe(0);
  });
});
