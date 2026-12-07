import { LM } from "./landmarks.js";
import { median, midpoint } from "./faceGeometryEngine.js";
import type { LiveFaceAnalysis, Point3D } from "./types.js";

/**
 * Standard RGBA pixel buffer compatible with browser ImageData
 * (`CanvasRenderingContext2D.getImageData()`) and Node/Vitest synthetic buffers.
 */
export interface ImageDataLike {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

export type FacialHairLevel = "CLEAN_SHAVEN" | "STUBBLE" | "SHORT_BEARD" | "FULL_BEARD";
export type ForeheadHairCoverage = "CLEAR_FOREHEAD" | "PARTIAL_BANGS" | "HEAVY_FOREHEAD_HAIR";

export interface FacialHairAnalysis {
  level: FacialHairLevel;
  hasMustache: boolean;
  /** 0–1 upper-lip mustache density. */
  mustacheDensity: number;
  /** 0–1 chin / goatee density. */
  chinDensity: number;
  /** 0–1 bilateral jaw / lower-cheek facial hair density. */
  jawDensity: number;
  /** 0–1 overall facial hair density. */
  overallDensity: number;
  /** 0–100 respirator/mask peripheral seal disruption score (higher = more disruption). */
  sealImpactScore: number;
  /** 0–1 analysis confidence based on ROI pixel coverage and face resolution. */
  confidence: number;
}

export interface HairAnalysis {
  foreheadCoverage: ForeheadHairCoverage;
  /** 0–1 density of hair/bangs covering the upper forehead band. */
  foreheadHairDensity: number;
  /** 0–1 density of hair occluding the left pre-auricular temple-ear corridor. */
  leftEarHairOcclusion: number;
  /** 0–1 density of hair occluding the right pre-auricular temple-ear corridor. */
  rightEarHairOcclusion: number;
  /** Estimated hair luminance (0–255 BT.601 Y). */
  estimatedHairLuminance: number;
  /** 0–1 analysis confidence based on ROI pixel coverage. */
  confidence: number;
}

export interface SurfaceAnalysisResult {
  facialHair: FacialHairAnalysis;
  hair: HairAnalysis;
  skinBaselineRgb: [number, number, number];
}

interface SkinBaseline {
  r: number;
  g: number;
  b: number;
  y: number;
  cb: number;
  cr: number;
  gradBaseline: number;
  stdYBaseline: number;
  sampleCount: number;
}

interface RoiMetrics {
  density: number;
  meanY: number;
  nonSkinMeanY: number | null;
  nonSkinFraction: number;
  validSamples: number;
  totalSamples: number;
}

const clamp = (v: number, min: number, max: number): number => {
  if (!Number.isFinite(v)) return min;
  return Math.max(min, Math.min(max, v));
};

const round3 = (v: number): number => (Number.isFinite(v) ? Math.round(v * 1000) / 1000 : 0);

function isFinitePoint(p: Point3D | undefined | null): p is Point3D {
  return (
    p != null &&
    Number.isFinite(p.x) &&
    Number.isFinite(p.y) &&
    Number.isFinite(p.z)
  );
}

function getLandmarkOrFallback(lm: Point3D[], index: number, fallback: Point3D): Point3D {
  const pt = lm[index];
  return isFinitePoint(pt) ? pt : fallback;
}

function rgbToY(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function rgbToCb(r: number, g: number, b: number): number {
  return 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
}

function rgbToCr(r: number, g: number, b: number): number {
  return 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
}

function readPixelRgb(
  image: ImageDataLike,
  px: number,
  py: number
): [number, number, number] | null {
  const ix = Math.round(px);
  const iy = Math.round(py);
  if (ix < 0 || ix >= image.width || iy < 0 || iy >= image.height) return null;
  const idx = (iy * image.width + ix) * 4;
  if (idx < 0 || idx + 2 >= image.data.length) return null;
  return [image.data[idx], image.data[idx + 1], image.data[idx + 2]];
}

function readPixelY(image: ImageDataLike, ix: number, iy: number): number | null {
  if (ix < 0 || ix >= image.width || iy < 0 || iy >= image.height) return null;
  const idx = (iy * image.width + ix) * 4;
  if (idx < 0 || idx + 2 >= image.data.length) return null;
  return rgbToY(image.data[idx], image.data[idx + 1], image.data[idx + 2]);
}

/**
 * Multi-scale (1px + 2px) local luminance gradient magnitude at (px, py)
 * so both fine 1px stubble/strands and broader hair textures are captured.
 */
function sampleLocalGradient(image: ImageDataLike, px: number, py: number): number {
  const ix = Math.round(px);
  const iy = Math.round(py);
  const c = readPixelY(image, ix, iy);
  if (c === null) return 0;

  let grad1 = 0;
  let count1 = 0;
  const l1 = readPixelY(image, ix - 1, iy);
  const r1 = readPixelY(image, ix + 1, iy);
  if (l1 !== null && r1 !== null) {
    grad1 += Math.abs(r1 - l1);
    count1++;
  } else if (r1 !== null) {
    grad1 += Math.abs(r1 - c);
    count1++;
  }
  const u1 = readPixelY(image, ix, iy - 1);
  const d1 = readPixelY(image, ix, iy + 1);
  if (u1 !== null && d1 !== null) {
    grad1 += Math.abs(d1 - u1);
    count1++;
  } else if (d1 !== null) {
    grad1 += Math.abs(d1 - c);
    count1++;
  }
  const g1 = count1 > 0 ? grad1 / count1 : 0;

  let grad2 = 0;
  let count2 = 0;
  const l2 = readPixelY(image, ix - 2, iy);
  const r2 = readPixelY(image, ix + 2, iy);
  if (l2 !== null && r2 !== null) {
    grad2 += Math.abs(r2 - l2);
    count2++;
  }
  const u2 = readPixelY(image, ix, iy - 2);
  const d2 = readPixelY(image, ix, iy + 2);
  if (u2 !== null && d2 !== null) {
    grad2 += Math.abs(d2 - u2);
    count2++;
  }
  const g2 = count2 > 0 ? grad2 / count2 : g1;

  return 0.65 * g1 + 0.35 * g2;
}

/**
 * Samples clean upper-cheekbone and mid-glabella reference skin patches
 * to establish a robust median skin RGB baseline and noise floor.
 */
function sampleSkinBaseline(
  image: ImageDataLike,
  lm: Point3D[],
  w: number,
  h: number,
  faceWidthPx: number
): SkinBaseline {
  const fallbackCenter: Point3D = { x: 0.5, y: 0.5, z: 0 };
  const leftEyeOuter = getLandmarkOrFallback(lm, LM.LEFT_EYE_OUTER, fallbackCenter);
  const leftEyeInner = getLandmarkOrFallback(lm, LM.LEFT_EYE_INNER, fallbackCenter);
  const rightEyeOuter = getLandmarkOrFallback(lm, LM.RIGHT_EYE_OUTER, fallbackCenter);
  const rightEyeInner = getLandmarkOrFallback(lm, LM.RIGHT_EYE_INNER, fallbackCenter);
  const leftCheek = getLandmarkOrFallback(lm, LM.FACE_LEFT_CHEEK, fallbackCenter);
  const rightCheek = getLandmarkOrFallback(lm, LM.FACE_RIGHT_CHEEK, fallbackCenter);
  const leftAlare = getLandmarkOrFallback(lm, LM.LEFT_ALARE, fallbackCenter);
  const rightAlare = getLandmarkOrFallback(lm, LM.RIGHT_ALARE, fallbackCenter);
  const nasion = getLandmarkOrFallback(lm, LM.NASION_BRIDGE, fallbackCenter);
  const glabella = getLandmarkOrFallback(lm, LM.GLABELLA, nasion);

  const leftEyeMid = midpoint(leftEyeOuter, leftEyeInner);
  const rightEyeMid = midpoint(rightEyeOuter, rightEyeInner);

  const patchRadius = clamp(faceWidthPx * 0.045, 2, 18);

  const patches: Array<{ cx: number; cy: number; rx: number; ry: number }> = [
    // Left upper cheekbone (below eye, outside nose)
    {
      cx: (0.55 * leftEyeMid.x + 0.25 * leftCheek.x + 0.2 * leftAlare.x) * w,
      cy: (0.55 * leftEyeMid.y + 0.45 * leftAlare.y) * h,
      rx: patchRadius,
      ry: patchRadius * 0.85,
    },
    // Right upper cheekbone
    {
      cx: (0.55 * rightEyeMid.x + 0.25 * rightCheek.x + 0.2 * rightAlare.x) * w,
      cy: (0.55 * rightEyeMid.y + 0.45 * rightAlare.y) * h,
      rx: patchRadius,
      ry: patchRadius * 0.85,
    },
    // Mid-glabella / upper nasal bridge
    {
      cx: (0.5 * glabella.x + 0.5 * nasion.x) * w,
      cy: (0.55 * glabella.y + 0.45 * nasion.y) * h,
      rx: patchRadius * 0.65,
      ry: patchRadius * 0.65,
    },
  ];

  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  const ys: number[] = [];
  const grads: number[] = [];

  const gridN = 5;
  for (const patch of patches) {
    for (let gy = 0; gy < gridN; gy++) {
      const ty = gridN > 1 ? (gy / (gridN - 1)) * 2 - 1 : 0;
      const py = patch.cy + ty * patch.ry;
      for (let gx = 0; gx < gridN; gx++) {
        const tx = gridN > 1 ? (gx / (gridN - 1)) * 2 - 1 : 0;
        const px = patch.cx + tx * patch.rx;
        const rgb = readPixelRgb(image, px, py);
        if (!rgb) continue;
        rs.push(rgb[0]);
        gs.push(rgb[1]);
        bs.push(rgb[2]);
        ys.push(rgbToY(rgb[0], rgb[1], rgb[2]));
        grads.push(sampleLocalGradient(image, px, py));
      }
    }
  }

  if (rs.length === 0) {
    return {
      r: 180,
      g: 140,
      b: 120,
      y: rgbToY(180, 140, 120),
      cb: rgbToCb(180, 140, 120),
      cr: rgbToCr(180, 140, 120),
      gradBaseline: 2,
      stdYBaseline: 2,
      sampleCount: 0,
    };
  }

  const r = Math.round(median(rs));
  const g = Math.round(median(gs));
  const b = Math.round(median(bs));
  const y = rgbToY(r, g, b);
  const cb = rgbToCb(r, g, b);
  const cr = rgbToCr(r, g, b);

  const meanY = ys.reduce((acc, v) => acc + v, 0) / ys.length;
  const varY = ys.reduce((acc, v) => acc + (v - meanY) * (v - meanY), 0) / ys.length;
  const stdYBaseline = Math.sqrt(varY);
  const gradBaseline = median(grads);

  return {
    r,
    g,
    b,
    y,
    cb,
    cr,
    gradBaseline,
    stdYBaseline,
    sampleCount: rs.length,
  };
}

/**
 * Evaluates a rectangular ROI using 3-signal fusion:
 *  1) High-frequency local texture / gradient energy & luminance variance
 *  2) Relative luminance contrast vs. skin baseline
 *  3) YCbCr chroma Euclidean distance from skin tone
 */
function analyzeRoi(
  image: ImageDataLike,
  skin: SkinBaseline,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  nx = 9,
  ny = 7,
  mode: "facialHair" | "hair" = "facialHair"
): RoiMetrics {
  const safeRx = Math.max(1, rx);
  const safeRy = Math.max(1, ry);
  const totalSamples = nx * ny;

  let validSamples = 0;
  let lumScoreSum = 0;
  let chromaScoreSum = 0;
  let gradSum = 0;
  let ySum = 0;
  let nonSkinCount = 0;
  let nonSkinYSum = 0;
  const ys: number[] = [];

  const darkDenom = Math.max(skin.y * 0.42, 32);
  const brightDenom = Math.max((255 - skin.y) * 0.55, 36);

  for (let iy = 0; iy < ny; iy++) {
    const ty = ny > 1 ? (iy / (ny - 1)) * 2 - 1 : 0;
    const py = cy + ty * safeRy;
    for (let ix = 0; ix < nx; ix++) {
      const tx = nx > 1 ? (ix / (nx - 1)) * 2 - 1 : 0;
      const px = cx + tx * safeRx;

      const rgb = readPixelRgb(image, px, py);
      if (!rgb) continue;

      const [r, g, b] = rgb;
      const y = rgbToY(r, g, b);
      const cb = rgbToCb(r, g, b);
      const cr = rgbToCr(r, g, b);
      const grad = sampleLocalGradient(image, px, py);

      const darkDelta = Math.max(0, skin.y - y);
      const brightDelta = Math.max(0, y - skin.y);
      const lumScore = clamp(Math.max(darkDelta / darkDenom, brightDelta / brightDenom), 0, 1);

      const chromaDist = Math.hypot(cb - skin.cb, cr - skin.cr);
      const chromaScore = clamp(Math.max(0, chromaDist - 4.0) / 22.0, 0, 1);

      const pixelExcessGrad = Math.max(0, grad - skin.gradBaseline * 1.15 - 2.0);
      const pixelTexScore = clamp(pixelExcessGrad / 22.0, 0, 1);

      // Per-pixel non-skin indicator (used especially for partial bangs / hair coverage)
      const pixelScore = Math.max(
        lumScore * 0.85 + chromaScore * 0.2,
        pixelTexScore * 0.88 + chromaScore * 0.15
      );
      if (pixelScore >= 0.32) {
        nonSkinCount++;
        nonSkinYSum += y;
      }

      lumScoreSum += lumScore;
      chromaScoreSum += chromaScore;
      gradSum += grad;
      ySum += y;
      ys.push(y);
      validSamples++;
    }
  }

  if (validSamples === 0) {
    return {
      density: 0,
      meanY: skin.y,
      nonSkinMeanY: null,
      nonSkinFraction: 0,
      validSamples: 0,
      totalSamples,
    };
  }

  const meanY = ySum / validSamples;
  const meanLumScore = lumScoreSum / validSamples;
  const meanChromaScore = chromaScoreSum / validSamples;
  const meanGrad = gradSum / validSamples;
  const nonSkinFraction = nonSkinCount / validSamples;

  const varY = ys.reduce((acc, v) => acc + (v - meanY) * (v - meanY), 0) / validSamples;
  const stdY = Math.sqrt(varY);

  const excessGrad = Math.max(0, meanGrad - skin.gradBaseline * 1.15 - 2.0);
  const excessStd = Math.max(0, stdY - skin.stdYBaseline * 1.15 - 2.5);
  const textureScore = clamp((excessGrad / 34.0) * 0.65 + (excessStd / 26.0) * 0.35, 0, 1);

  const dominantSignal = Math.max(
    meanLumScore * 0.85 + meanChromaScore * 0.2,
    textureScore * 0.88 + meanChromaScore * 0.15
  );
  const blendedSignal = 0.42 * meanLumScore + 0.38 * textureScore + 0.2 * meanChromaScore;
  const fusedScore = clamp(0.6 * dominantSignal + 0.4 * blendedSignal, 0, 1);

  // For forehead/ear hair zones, weight spatial coverage heavily so partial bangs aren't inflated by edge variance
  const density =
    mode === "hair"
      ? clamp(nonSkinFraction * 0.8 + meanLumScore * 0.2, 0, 1)
      : fusedScore;

  return {
    density: round3(density),
    meanY,
    nonSkinMeanY: nonSkinCount > 0 ? nonSkinYSum / nonSkinCount : null,
    nonSkinFraction,
    validSamples,
    totalSamples,
  };
}

function classifyFacialHairLevel(beardDensity: number): FacialHairLevel {
  if (beardDensity < 0.16) return "CLEAN_SHAVEN";
  if (beardDensity < 0.44) return "STUBBLE";
  if (beardDensity < 0.66) return "SHORT_BEARD";
  return "FULL_BEARD";
}

function classifyForeheadCoverage(foreheadHairDensity: number): ForeheadHairCoverage {
  if (foreheadHairDensity < 0.22) return "CLEAR_FOREHEAD";
  if (foreheadHairDensity < 0.52) return "PARTIAL_BANGS";
  return "HEAVY_FOREHEAD_HAIR";
}

/**
 * Performs 100% on-device pixel analysis of facial hair (mustache, stubble, short/full beard)
 * and scalp hair occlusion (forehead bangs and left/right ear corridors) in < 1 ms.
 */
export function analyzeFacialSurface(
  image: ImageDataLike,
  analysis: LiveFaceAnalysis
): SurfaceAnalysisResult {
  const invalidImage =
    !image ||
    !(image.data instanceof Uint8ClampedArray) ||
    !Number.isFinite(image.width) ||
    !Number.isFinite(image.height) ||
    image.width <= 0 ||
    image.height <= 0 ||
    image.data.length < image.width * image.height * 4;

  if (invalidImage || !analysis || !Array.isArray(analysis.landmarks) || analysis.landmarks.length === 0) {
    return {
      facialHair: {
        level: "CLEAN_SHAVEN",
        hasMustache: false,
        mustacheDensity: 0,
        chinDensity: 0,
        jawDensity: 0,
        overallDensity: 0,
        sealImpactScore: 0,
        confidence: 0,
      },
      hair: {
        foreheadCoverage: "CLEAR_FOREHEAD",
        foreheadHairDensity: 0,
        leftEarHairOcclusion: 0,
        rightEarHairOcclusion: 0,
        estimatedHairLuminance: 60,
        confidence: 0,
      },
      skinBaselineRgb: [180, 140, 120],
    };
  }

  const lm = analysis.landmarks;
  const w = image.width;
  const h = image.height;

  const fallbackCenter: Point3D = { x: 0.5, y: 0.5, z: 0 };
  const foreheadTop = getLandmarkOrFallback(lm, LM.FOREHEAD_TOP, fallbackCenter);
  const glabella = getLandmarkOrFallback(lm, LM.GLABELLA, getLandmarkOrFallback(lm, LM.NASION_BRIDGE, fallbackCenter));
  const subnasale = getLandmarkOrFallback(lm, LM.SUBNASALE, fallbackCenter);
  const upperLipTop = getLandmarkOrFallback(
    lm,
    LM.UPPER_LIP_TOP,
    getLandmarkOrFallback(lm, LM.UPPER_LIP_CENTER, subnasale)
  );
  const mouthLeft = getLandmarkOrFallback(lm, LM.MOUTH_LEFT, fallbackCenter);
  const mouthRight = getLandmarkOrFallback(lm, LM.MOUTH_RIGHT, fallbackCenter);
  const chinDip = getLandmarkOrFallback(lm, LM.MENTOLABIAL_DIP, fallbackCenter);
  const chinProm = getLandmarkOrFallback(lm, LM.CHIN_PROMINENCE, chinDip);
  const chinBottom = getLandmarkOrFallback(lm, LM.CHIN_BOTTOM, chinProm);
  const cheekLeft = getLandmarkOrFallback(lm, LM.FACE_LEFT_CHEEK, fallbackCenter);
  const cheekRight = getLandmarkOrFallback(lm, LM.FACE_RIGHT_CHEEK, fallbackCenter);
  const templeLeft = getLandmarkOrFallback(lm, LM.TEMPLE_LEFT, cheekLeft);
  const templeRight = getLandmarkOrFallback(lm, LM.TEMPLE_RIGHT, cheekRight);
  const jawLeft = getLandmarkOrFallback(lm, LM.JAW_LEFT, cheekLeft);
  const jawRight = getLandmarkOrFallback(lm, LM.JAW_RIGHT, cheekRight);

  const faceWidthPx = Math.max(Math.abs(cheekRight.x - cheekLeft.x) * w, 16);
  const faceHeightPx = Math.max(Math.abs(chinBottom.y - foreheadTop.y) * h, 20);
  const mouthWidthPx = Math.max(Math.abs(mouthRight.x - mouthLeft.x) * w, faceWidthPx * 0.25);

  // 1. Build robust median skin baseline from clean upper cheekbones + mid-glabella
  const skin = sampleSkinBaseline(image, lm, w, h, faceWidthPx);

  // 2. Evaluate 4 facial hair zones
  const mustacheCx = ((mouthLeft.x + mouthRight.x) * 0.5) * w;
  const mustacheCy = (0.52 * subnasale.y + 0.48 * upperLipTop.y) * h;
  const mustacheRx = clamp(mouthWidthPx * 0.36, 4, faceWidthPx * 0.25);
  const mustacheRy = clamp(Math.abs(upperLipTop.y - subnasale.y) * h * 0.36, 2, faceHeightPx * 0.08);
  const mustacheRoi = analyzeRoi(image, skin, mustacheCx, mustacheCy, mustacheRx, mustacheRy, 9, 5, "facialHair");

  const chinCx = chinProm.x * w;
  const chinCy = (0.35 * chinDip.y + 0.65 * chinBottom.y) * h;
  const chinRx = clamp(mouthWidthPx * 0.34, 4, faceWidthPx * 0.25);
  const chinRy = clamp(Math.abs(chinBottom.y - chinDip.y) * h * 0.38, 3, faceHeightPx * 0.12);
  const chinRoi = analyzeRoi(image, skin, chinCx, chinCy, chinRx, chinRy, 9, 7, "facialHair");

  const leftJawCx = (0.65 * jawLeft.x + 0.35 * mouthLeft.x) * w;
  const leftJawCy = (0.55 * jawLeft.y + 0.45 * chinDip.y) * h;
  const jawRx = clamp(faceWidthPx * 0.095, 3, faceWidthPx * 0.16);
  const jawRy = clamp(faceHeightPx * 0.095, 3, faceHeightPx * 0.16);
  const leftJawRoi = analyzeRoi(image, skin, leftJawCx, leftJawCy, jawRx, jawRy, 7, 7, "facialHair");

  const rightJawCx = (0.65 * jawRight.x + 0.35 * mouthRight.x) * w;
  const rightJawCy = (0.55 * jawRight.y + 0.45 * chinDip.y) * h;
  const rightJawRoi = analyzeRoi(image, skin, rightJawCx, rightJawCy, jawRx, jawRy, 7, 7, "facialHair");

  const mustacheDensity = mustacheRoi.density;
  const chinDensity = chinRoi.density;
  const jawWeightL = leftJawRoi.validSamples;
  const jawWeightR = rightJawRoi.validSamples;
  const jawDensity =
    jawWeightL + jawWeightR > 0
      ? round3((leftJawRoi.density * jawWeightL + rightJawRoi.density * jawWeightR) / (jawWeightL + jawWeightR))
      : 0;

  const overallDensity = round3(
    clamp(0.2 * mustacheDensity + 0.4 * chinDensity + 0.4 * jawDensity, 0, 1)
  );
  const beardComposite = 0.45 * chinDensity + 0.45 * jawDensity + 0.1 * mustacheDensity;
  const level = classifyFacialHairLevel(beardComposite);
  const hasMustache = mustacheDensity >= 0.28;
  const sealImpactScore = Math.round(
    clamp((0.45 * jawDensity + 0.4 * chinDensity + 0.15 * mustacheDensity) * 100, 0, 100)
  );

  const facialValidTotal =
    mustacheRoi.validSamples + chinRoi.validSamples + leftJawRoi.validSamples + rightJawRoi.validSamples;
  const facialExpectedTotal =
    mustacheRoi.totalSamples + chinRoi.totalSamples + leftJawRoi.totalSamples + rightJawRoi.totalSamples;
  const skinCoverage = clamp(skin.sampleCount / 45, 0, 1);
  const facialCoverage = facialExpectedTotal > 0 ? facialValidTotal / facialExpectedTotal : 0;
  const resolutionFactor = clamp(faceWidthPx / 120, 0.35, 1.0);
  const facialConfidence = round3(
    clamp((0.45 * skinCoverage + 0.55 * facialCoverage) * resolutionFactor, 0, 0.98)
  );

  // 3. Evaluate 3 hair zones: forehead/hairline band + left/right temple-ear corridors
  const foreheadBandTopY = foreheadTop.y * h - faceHeightPx * 0.03;
  const foreheadBandBotY = (foreheadTop.y + 0.48 * Math.max(glabella.y - foreheadTop.y, 0.06)) * h;
  const foreheadCx = foreheadTop.x * w;
  const foreheadCy = (foreheadBandTopY + foreheadBandBotY) * 0.5;
  const foreheadRx = clamp(faceWidthPx * 0.28, 6, faceWidthPx * 0.36);
  const foreheadRy = clamp((foreheadBandBotY - foreheadBandTopY) * 0.5, 3, faceHeightPx * 0.15);
  const foreheadRoi = analyzeRoi(image, skin, foreheadCx, foreheadCy, foreheadRx, foreheadRy, 11, 7, "hair");

  const leftSign = cheekLeft.x <= cheekRight.x ? 1 : -1;
  const earCorrRx = clamp(faceWidthPx * 0.07, 3, faceWidthPx * 0.12);
  const earCorrRy = clamp(faceHeightPx * 0.12, 4, faceHeightPx * 0.18);

  const leftEarCx = templeLeft.x * w - leftSign * faceWidthPx * 0.035;
  const leftEarCy = (0.55 * templeLeft.y + 0.45 * cheekLeft.y) * h;
  const leftEarRoi = analyzeRoi(image, skin, leftEarCx, leftEarCy, earCorrRx, earCorrRy, 7, 7, "hair");

  const rightEarCx = templeRight.x * w + leftSign * faceWidthPx * 0.035;
  const rightEarCy = (0.55 * templeRight.y + 0.45 * cheekRight.y) * h;
  const rightEarRoi = analyzeRoi(image, skin, rightEarCx, rightEarCy, earCorrRx, earCorrRy, 7, 7, "hair");

  const foreheadHairDensity = foreheadRoi.density;
  const foreheadCoverage = classifyForeheadCoverage(foreheadHairDensity);
  const leftEarHairOcclusion = leftEarRoi.density;
  const rightEarHairOcclusion = rightEarRoi.density;

  // Estimate hair luminance from detected non-skin hair pixels (or crown sample above forehead)
  const hairLumSamples: number[] = [];
  if (foreheadRoi.nonSkinMeanY !== null) hairLumSamples.push(foreheadRoi.nonSkinMeanY);
  if (leftEarRoi.nonSkinMeanY !== null) hairLumSamples.push(leftEarRoi.nonSkinMeanY);
  if (rightEarRoi.nonSkinMeanY !== null) hairLumSamples.push(rightEarRoi.nonSkinMeanY);

  let estimatedHairLuminance: number;
  if (hairLumSamples.length > 0) {
    estimatedHairLuminance = Math.round(
      clamp(hairLumSamples.reduce((a, b) => a + b, 0) / hairLumSamples.length, 0, 255)
    );
  } else {
    // Fallback: sample a small strip just above FOREHEAD_TOP (hairline / crown)
    const crownRoi = analyzeRoi(
      image,
      skin,
      foreheadCx,
      foreheadTop.y * h - faceHeightPx * 0.08,
      foreheadRx * 0.7,
      Math.max(2, faceHeightPx * 0.04),
      7,
      3,
      "hair"
    );
    estimatedHairLuminance = Math.round(
      clamp(crownRoi.validSamples > 0 ? crownRoi.meanY : foreheadRoi.meanY, 0, 255)
    );
  }

  const hairValidTotal = foreheadRoi.validSamples + leftEarRoi.validSamples + rightEarRoi.validSamples;
  const hairExpectedTotal = foreheadRoi.totalSamples + leftEarRoi.totalSamples + rightEarRoi.totalSamples;
  const hairCoverage = hairExpectedTotal > 0 ? hairValidTotal / hairExpectedTotal : 0;
  const hairConfidence = round3(
    clamp((0.4 * skinCoverage + 0.6 * hairCoverage) * resolutionFactor, 0, 0.98)
  );

  return {
    facialHair: {
      level,
      hasMustache,
      mustacheDensity,
      chinDensity,
      jawDensity,
      overallDensity,
      sealImpactScore,
      confidence: facialConfidence,
    },
    hair: {
      foreheadCoverage,
      foreheadHairDensity,
      leftEarHairOcclusion,
      rightEarHairOcclusion,
      estimatedHairLuminance,
      confidence: hairConfidence,
    },
    skinBaselineRgb: [skin.r, skin.g, skin.b],
  };
}
