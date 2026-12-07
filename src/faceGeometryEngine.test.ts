import { describe, expect, it } from "vitest";
import {
  aggregateFrontalSamples,
  analyzeFrame,
  calibrateWithCard,
  classifyChinProfile,
  classifyNasalBridge,
  classifyNoseProjection,
  computeFacialSymmetryScore,
  computeHeadPose,
  computeIrisDiameterPx,
  computeScaleMmPerPx,
  dist2DPx,
  dist3DPx,
  extractSideProfileSample,
  median,
  mergeWithSideProfile,
  midpoint,
  STANDARD_CARD_WIDTH_MM,
} from "./faceGeometryEngine.js";
import { LM } from "./landmarks.js";
import { DEFAULT_CALIBRATION_ANCHOR, Point3D } from "./types.js";

function buildSyntheticFace(opts?: {
  frameWidth?: number;
  frameHeight?: number;
  pxPerMm?: number;
  irisMm?: number;
  ipdMm?: number;
  intercanthalMm?: number;
  noseWidthMm?: number;
  bridgeToChinDipMm?: number;
  mouthWidthMm?: number;
  faceWidthMm?: number;
  jawWidthMm?: number;
  templeWidthMm?: number;
  nasalBridgeHeightMm?: number;
  centerX?: number;
  centerY?: number;
}): Point3D[] {
  const frameW = opts?.frameWidth ?? 1000;
  const frameH = opts?.frameHeight ?? 1000;
  const pxPerMm = opts?.pxPerMm ?? 4;
  const irisMm = opts?.irisMm ?? 11.7;
  const ipdMm = opts?.ipdMm ?? 63;
  const intercanthalMm = opts?.intercanthalMm ?? 35;
  const noseWidthMm = opts?.noseWidthMm ?? 39;
  const bridgeToChinDipMm = opts?.bridgeToChinDipMm ?? 92;
  const mouthWidthMm = opts?.mouthWidthMm ?? 52;
  const faceWidthMm = opts?.faceWidthMm ?? 140;
  const jawWidthMm = opts?.jawWidthMm ?? 112;
  const templeWidthMm = opts?.templeWidthMm ?? 136;
  const nasalBridgeHeightMm = opts?.nasalBridgeHeightMm ?? 10.5;
  const cx = opts?.centerX ?? 0.5;
  const cy = opts?.centerY ?? 0.45;

  const pts: Point3D[] = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({
    x: cx,
    y: cy,
    z: 0,
  }));
  const mmX = (v: number) => cx + (v * pxPerMm) / frameW;
  const mmY = (v: number) => cy + (v * pxPerMm) / frameH;
  const mmZ = (v: number) => -(v * pxPerMm) / frameW;

  const halfIpd = ipdMm / 2;
  const halfInner = intercanthalMm / 2;
  const ir = irisMm / 2;

  pts[LM.LEFT_IRIS_CENTER] = { x: mmX(-halfIpd), y: mmY(0), z: 0 };
  pts[LM.LEFT_IRIS_LEFT] = { x: mmX(-halfIpd - ir), y: mmY(0), z: 0 };
  pts[LM.LEFT_IRIS_RIGHT] = { x: mmX(-halfIpd + ir), y: mmY(0), z: 0 };
  pts[LM.LEFT_IRIS_TOP] = { x: mmX(-halfIpd), y: mmY(-ir), z: 0 };
  pts[LM.LEFT_IRIS_BOTTOM] = { x: mmX(-halfIpd), y: mmY(ir), z: 0 };

  pts[LM.RIGHT_IRIS_CENTER] = { x: mmX(halfIpd), y: mmY(0), z: 0 };
  pts[LM.RIGHT_IRIS_LEFT] = { x: mmX(halfIpd - ir), y: mmY(0), z: 0 };
  pts[LM.RIGHT_IRIS_RIGHT] = { x: mmX(halfIpd + ir), y: mmY(0), z: 0 };
  pts[LM.RIGHT_IRIS_TOP] = { x: mmX(halfIpd), y: mmY(-ir), z: 0 };
  pts[LM.RIGHT_IRIS_BOTTOM] = { x: mmX(halfIpd), y: mmY(ir), z: 0 };

  const eyeHalfWidth = halfIpd - halfInner;
  pts[LM.LEFT_EYE_OUTER] = { x: mmX(-halfIpd - eyeHalfWidth), y: mmY(0), z: 0 };
  pts[LM.LEFT_EYE_INNER] = { x: mmX(-halfInner), y: mmY(0), z: 0 };
  pts[LM.RIGHT_EYE_INNER] = { x: mmX(halfInner), y: mmY(0), z: 0 };
  pts[LM.RIGHT_EYE_OUTER] = { x: mmX(halfIpd + eyeHalfWidth), y: mmY(0), z: 0 };

  pts[LM.NASION_BRIDGE] = { x: mmX(0), y: mmY(0), z: mmZ(nasalBridgeHeightMm) };
  pts[LM.UPPER_BRIDGE] = { x: mmX(0), y: mmY(6), z: mmZ(nasalBridgeHeightMm) };
  pts[LM.SUBNASALE] = { x: mmX(0), y: mmY(52), z: 0 };
  pts[LM.NOSE_TIP] = { x: mmX(0), y: mmY(48), z: mmZ(19) };
  pts[LM.LEFT_ALARE] = { x: mmX(-noseWidthMm / 2), y: mmY(52), z: 0 };
  pts[LM.RIGHT_ALARE] = { x: mmX(noseWidthMm / 2), y: mmY(52), z: 0 };
  pts[LM.LEFT_NOSTRIL_RIM] = pts[LM.LEFT_ALARE];
  pts[LM.RIGHT_NOSTRIL_RIM] = pts[LM.RIGHT_ALARE];
  pts[LM.LEFT_BRIDGE_WALL] = { x: mmX(-9), y: mmY(4), z: 0 };
  pts[LM.RIGHT_BRIDGE_WALL] = { x: mmX(9), y: mmY(4), z: 0 };

  pts[LM.MOUTH_LEFT] = { x: mmX(-mouthWidthMm / 2), y: mmY(74), z: 0 };
  pts[LM.MOUTH_RIGHT] = { x: mmX(mouthWidthMm / 2), y: mmY(74), z: 0 };
  pts[LM.UPPER_LIP_CENTER] = { x: mmX(0), y: mmY(72), z: 0 };
  pts[LM.LOWER_LIP_CENTER] = { x: mmX(0), y: mmY(74), z: 0 };
  pts[LM.MENTOLABIAL_DIP] = { x: mmX(0), y: mmY(bridgeToChinDipMm), z: 0 };
  pts[LM.CHIN_PROMINENCE] = { x: mmX(0), y: mmY(bridgeToChinDipMm + 10), z: mmZ(4) };
  pts[LM.CHIN_BOTTOM] = { x: mmX(0), y: mmY(bridgeToChinDipMm + 24), z: 0 };

  pts[LM.FOREHEAD_TOP] = { x: mmX(0), y: mmY(-70), z: 0 };
  pts[LM.FACE_LEFT_CHEEK] = { x: mmX(-faceWidthMm / 2), y: mmY(18), z: 0 };
  pts[LM.FACE_RIGHT_CHEEK] = { x: mmX(faceWidthMm / 2), y: mmY(18), z: 0 };
  pts[LM.JAW_LEFT] = { x: mmX(-jawWidthMm / 2), y: mmY(78), z: 0 };
  pts[LM.JAW_RIGHT] = { x: mmX(jawWidthMm / 2), y: mmY(78), z: 0 };
  pts[LM.TEMPLE_LEFT] = { x: mmX(-templeWidthMm / 2), y: mmY(-16), z: 0 };
  pts[LM.TEMPLE_RIGHT] = { x: mmX(templeWidthMm / 2), y: mmY(-16), z: 0 };
  return pts;
}

describe("FitScan 3D Face Geometry Engine", () => {
  describe("Core Anthropometry & New v1.1 Metrics", () => {
    it("recovers exact millimeter facial dimensions including intercanthal, jaw, temple, and symmetry", () => {
      const lm = buildSyntheticFace({
        ipdMm: 64,
        intercanthalMm: 34,
        noseWidthMm: 40,
        bridgeToChinDipMm: 94,
        mouthWidthMm: 54,
        faceWidthMm: 142,
        jawWidthMm: 114,
        templeWidthMm: 138,
      });
      const res = analyzeFrame(lm, 1000, 1000)!;
      expect(res).not.toBeNull();
      expect(res.measurements.interpupillaryDistanceMm).toBeCloseTo(64, 0);
      expect(res.measurements.intercanthalWidthMm).toBeCloseTo(34, 0);
      expect(res.measurements.noseWidthMm).toBeCloseTo(40, 0);
      expect(res.measurements.noseBridgeToChinDipMm).toBeCloseTo(94, 0);
      expect(res.measurements.mouthWidthMm).toBeCloseTo(54, 0);
      expect(res.measurements.faceWidthMm).toBeCloseTo(142, 0);
      expect(res.measurements.jawWidthMm).toBeCloseTo(114, 0);
      expect(res.measurements.templeWidthMm).toBeCloseTo(138, 0);
      expect(res.measurements.facialSymmetryScore).toBeGreaterThanOrEqual(99);
      expect(res.measurements.facialSymmetryScore).toBeLessThanOrEqual(100);
      expect(res.isReadyForFrontCapture).toBe(true);
    });

    it("scores a symmetric face ~95-100 and an intentionally asymmetric face significantly lower", () => {
      const symLm = buildSyntheticFace();
      const symScore = computeFacialSymmetryScore(symLm, 1000, 1000);
      expect(symScore).toBeGreaterThanOrEqual(98);
      expect(symScore).toBeLessThanOrEqual(100);

      const asymLm = symLm.map((p) => ({ ...p }));
      // Shift right-side landmarks outward significantly to introduce bilateral asymmetry
      asymLm[LM.RIGHT_EYE_OUTER] = { ...asymLm[LM.RIGHT_EYE_OUTER], x: asymLm[LM.RIGHT_EYE_OUTER].x + 0.08 };
      asymLm[LM.FACE_RIGHT_CHEEK] = { ...asymLm[LM.FACE_RIGHT_CHEEK], x: asymLm[LM.FACE_RIGHT_CHEEK].x + 0.12 };
      asymLm[LM.RIGHT_ALARE] = { ...asymLm[LM.RIGHT_ALARE], x: asymLm[LM.RIGHT_ALARE].x + 0.05 };
      asymLm[LM.MOUTH_RIGHT] = { ...asymLm[LM.MOUTH_RIGHT], x: asymLm[LM.MOUTH_RIGHT].x + 0.06 };

      const asymRes = analyzeFrame(asymLm, 1000, 1000)!;
      expect(asymRes.measurements.facialSymmetryScore).toBeLessThan(82);
      expect(asymRes.measurements.facialSymmetryScore).toBeGreaterThan(0);
    });

    it("handles horizontally mirrored front cameras without wrapping roll angle", () => {
      const lm = buildSyntheticFace();
      const mirrored = lm.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z }));
      const res = analyzeFrame(mirrored, 1000, 1000)!;
      expect(Math.abs(res.headPose.rollDeg)).toBeLessThan(1);
      expect(res.isReadyForFrontCapture).toBe(true);
    });

    it("falls back cleanly to 468-landmark mode (no iris landmarks)", () => {
      const lm468 = buildSyntheticFace().slice(0, LM.STANDARD_COUNT);
      const res = analyzeFrame(lm468, 1000, 1000)!;
      expect(res).not.toBeNull();
      expect(res.irisDiameterPx).toBe(0);
      expect(res.ipdPx).toBeGreaterThan(25);
      expect(res.mmPerPx).toBeGreaterThan(0);
      expect(res.measurements.confidenceScore).toBeCloseTo(0.72, 2);
    });

    it("classifies nasal bridge, nose projection, and chin profiles across thresholds", () => {
      expect(classifyNasalBridge(6.0)).toBe("LOW");
      expect(classifyNasalBridge(10.0)).toBe("MEDIUM");
      expect(classifyNasalBridge(14.0)).toBe("HIGH");
      expect(classifyNasalBridge(Number.NaN)).toBe("MEDIUM");

      expect(classifyNoseProjection(17.0)).toBe("COMPACT");
      expect(classifyNoseProjection(22.0)).toBe("STANDARD");
      expect(classifyNoseProjection(29.0)).toBe("PROMINENT");
      expect(classifyNoseProjection(Number.NaN)).toBe("STANDARD");

      expect(classifyChinProfile(-12.0)).toBe("RECESSED");
      expect(classifyChinProfile(-5.0)).toBe("BALANCED");
      expect(classifyChinProfile(2.0)).toBe("PROMINENT");
      expect(classifyChinProfile(Number.NaN)).toBe("BALANCED");
    });
  });

  describe("Portrait Mobile Viewport Cover-Crop Math", () => {
    it("recomputes faceWidthRatio and centering accurately for 1280x960 cropped to 390x844", () => {
      // Build a face that is 320px wide in a 1280x960 feed (raw ratio = 0.25, below 0.26)
      // At pxPerMm = 2.2857, faceWidthMm = 140 => 320px wide
      const frameW = 1280;
      const frameH = 960;
      const viewportW = 390;
      const viewportH = 844;
      const pxPerMm = 320 / 140;

      const lm = buildSyntheticFace({
        frameWidth: frameW,
        frameHeight: frameH,
        pxPerMm,
        faceWidthMm: 140,
        centerX: 0.5,
        centerY: 0.45,
      });

      const raw = analyzeFrame(lm, frameW, frameH)!;
      expect(raw.faceWidthRatio).toBeCloseTo(0.25, 2);
      expect(raw.isDistanceGood).toBe(false);

      const cropped = analyzeFrame(lm, frameW, frameH, DEFAULT_CALIBRATION_ANCHOR, viewportW, viewportH)!;
      const expectedCoverScale = Math.max(viewportW / frameW, viewportH / frameH); // 844/960
      const expectedRatio = (320 * expectedCoverScale) / viewportW; // ~0.7214
      expect(cropped.faceWidthRatio).toBeCloseTo(expectedRatio, 3);
      expect(cropped.isDistanceGood).toBe(true);
      expect(cropped.isCentered).toBe(true);
      expect(cropped.isReadyForFrontCapture).toBe(true);

      // An off-center face at x=0.30 is centered in raw landscape (0.30 in [0.20, 0.80]),
      // but falls outside the 390x844 portrait cover-crop!
      const offCenterLm = buildSyntheticFace({
        frameWidth: frameW,
        frameHeight: frameH,
        pxPerMm,
        faceWidthMm: 140,
        centerX: 0.3,
        centerY: 0.45,
      });
      const offRaw = analyzeFrame(offCenterLm, frameW, frameH)!;
      expect(offRaw.isCentered).toBe(true);

      const offCropped = analyzeFrame(
        offCenterLm,
        frameW,
        frameH,
        DEFAULT_CALIBRATION_ANCHOR,
        viewportW,
        viewportH
      )!;
      expect(offCropped.isCentered).toBe(false);
      expect(offCropped.isReadyForFrontCapture).toBe(false);
    });
  });

  describe("Card Calibration & Blink Guard", () => {
    it("calibrates personal iris & IPD precisely with an 85.6 mm ID-1 card", () => {
      const lm = buildSyntheticFace({
        pxPerMm: 4,
        irisMm: 12.6,
        ipdMm: 68,
        noseWidthMm: 42,
        bridgeToChinDipMm: 96,
      });
      const pre = analyzeFrame(lm, 1000, 1000)!;
      const { anchor, measurements } = calibrateWithCard(STANDARD_CARD_WIDTH_MM * 4, pre);
      expect(anchor.method).toBe("CARD_CALIBRATED");
      expect(anchor.personalIrisDiameterMm).toBeCloseTo(12.6, 1);
      expect(anchor.personalIpdMm).toBeCloseTo(68, 1);
      expect(measurements.noseWidthMm).toBeCloseTo(42, 0);
      expect(measurements.noseBridgeToChinDipMm).toBeCloseTo(96, 0);
    });

    it("clamps card calibration safely with tiny, zero, negative, NaN, or huge cardWidthPx", () => {
      const pre = analyzeFrame(buildSyntheticFace(), 1000, 1000)!;

      for (const badWidth of [0, -50, 5, Number.NaN, Number.POSITIVE_INFINITY]) {
        const res = calibrateWithCard(badWidth, pre);
        expect(res.anchor.cardWidthPx).toBe(30);
        expect(res.anchor.personalIrisDiameterMm).toBeGreaterThanOrEqual(10.2);
        expect(res.anchor.personalIrisDiameterMm).toBeLessThanOrEqual(13.4);
        if (res.anchor.personalIpdMm !== null) {
          expect(res.anchor.personalIpdMm).toBeGreaterThanOrEqual(51);
          expect(res.anchor.personalIpdMm).toBeLessThanOrEqual(76);
        }
        expect(Number.isFinite(res.measurements.faceWidthMm)).toBe(true);
      }

      const huge = calibrateWithCard(10000, pre);
      expect(huge.anchor.cardWidthPx).toBe(10000);
      expect(huge.anchor.personalIrisDiameterMm).toBe(10.2);
      expect(huge.anchor.personalIpdMm).toBe(51);
      expect(Number.isFinite(huge.measurements.noseWidthMm)).toBe(true);
    });

    it("guards iris scale against blinks/squints without inflating nose mm", () => {
      const normal = buildSyntheticFace({ noseWidthMm: 39.0, bridgeToChinDipMm: 92.0 });
      const squinting = normal.map((p) => ({ ...p }));
      // Collapse vertical iris diameter to ~34% of horizontal HVID (full blink/squint)
      squinting[LM.LEFT_IRIS_TOP] = { ...squinting[LM.LEFT_IRIS_CENTER], y: squinting[LM.LEFT_IRIS_CENTER].y - 0.008 };
      squinting[LM.LEFT_IRIS_BOTTOM] = { ...squinting[LM.LEFT_IRIS_CENTER], y: squinting[LM.LEFT_IRIS_CENTER].y + 0.008 };
      squinting[LM.RIGHT_IRIS_TOP] = { ...squinting[LM.RIGHT_IRIS_CENTER], y: squinting[LM.RIGHT_IRIS_CENTER].y - 0.008 };
      squinting[LM.RIGHT_IRIS_BOTTOM] = { ...squinting[LM.RIGHT_IRIS_CENTER], y: squinting[LM.RIGHT_IRIS_CENTER].y + 0.008 };

      const aNormal = analyzeFrame(normal, 1000, 1000)!;
      const aSquint = analyzeFrame(squinting, 1000, 1000)!;
      expect(Math.abs(aNormal.irisDiameterPx - aSquint.irisDiameterPx)).toBeLessThan(0.5);
      expect(Math.abs(aNormal.measurements.noseWidthMm - aSquint.measurements.noseWidthMm)).toBeLessThan(0.8);
      expect(Math.abs(aNormal.measurements.noseBridgeToChinDipMm - aSquint.measurements.noseBridgeToChinDipMm)).toBeLessThan(1.5);
    });
  });

  describe("Side Profile, Locked Scale Clamping & Median Outlier Rejection", () => {
    it("clamps side-profile scale within ±20% of lockedFrontalMmPerPx even with extreme iris distortion", () => {
      const base = analyzeFrame(buildSyntheticFace(), 1000, 1000)!;
      const locked = 0.25;

      // Construct a side-profile frame with nose tip offset horizontally
      const makeSideAnalysis = (irisRadiusNorm: number) => {
        const lm = buildSyntheticFace();
        lm[LM.NOSE_TIP] = { x: lm[LM.SUBNASALE].x + 0.06, y: lm[LM.SUBNASALE].y - 0.01, z: -0.05 };
        lm[LM.UPPER_BRIDGE] = { x: lm[LM.NASION_BRIDGE].x + 0.03, y: lm[LM.UPPER_BRIDGE].y, z: -0.04 };
        // Distort both irises to force extreme nearEyeMmPerPx
        lm[LM.LEFT_IRIS_LEFT] = { x: lm[LM.LEFT_IRIS_CENTER].x - irisRadiusNorm, y: lm[LM.LEFT_IRIS_CENTER].y, z: 0 };
        lm[LM.LEFT_IRIS_RIGHT] = { x: lm[LM.LEFT_IRIS_CENTER].x + irisRadiusNorm, y: lm[LM.LEFT_IRIS_CENTER].y, z: 0 };
        lm[LM.LEFT_IRIS_TOP] = { x: lm[LM.LEFT_IRIS_CENTER].x, y: lm[LM.LEFT_IRIS_CENTER].y - irisRadiusNorm, z: 0 };
        lm[LM.LEFT_IRIS_BOTTOM] = { x: lm[LM.LEFT_IRIS_CENTER].x, y: lm[LM.LEFT_IRIS_CENTER].y + irisRadiusNorm, z: 0 };
        lm[LM.RIGHT_IRIS_LEFT] = { x: lm[LM.RIGHT_IRIS_CENTER].x - irisRadiusNorm, y: lm[LM.RIGHT_IRIS_CENTER].y, z: 0 };
        lm[LM.RIGHT_IRIS_RIGHT] = { x: lm[LM.RIGHT_IRIS_CENTER].x + irisRadiusNorm, y: lm[LM.RIGHT_IRIS_CENTER].y, z: 0 };
        lm[LM.RIGHT_IRIS_TOP] = { x: lm[LM.RIGHT_IRIS_CENTER].x, y: lm[LM.RIGHT_IRIS_CENTER].y - irisRadiusNorm, z: 0 };
        lm[LM.RIGHT_IRIS_BOTTOM] = { x: lm[LM.RIGHT_IRIS_CENTER].x, y: lm[LM.RIGHT_IRIS_CENTER].y + irisRadiusNorm, z: 0 };
        const a = analyzeFrame(lm, 1000, 1000)!;
        return { ...a, headPose: { ...a.headPose, yawDeg: 45, isSideProfileAligned: true } };
      };

      // Tiny iris (6px => nearEyeMmPerPx ~1.95, far above locked=0.25) vs Huge iris (200px => nearEyeMmPerPx ~0.058, far below locked=0.25)
      const tinyIrisSide = makeSideAnalysis(0.003);
      const hugeIrisSide = makeSideAnalysis(0.1);

      const sTinyLocked = extractSideProfileSample(tinyIrisSide, locked);
      const sHugeLocked = extractSideProfileSample(hugeIrisSide, locked);
      const sTinyUnlocked = extractSideProfileSample(tinyIrisSide, null);

      // With ±20% lock, ratio of projection/bridge between tiny & huge iris is bounded <= 1.2/0.8 = 1.5x
      expect(sTinyLocked.nasalBridgeHeightMm / sHugeLocked.nasalBridgeHeightMm).toBeLessThanOrEqual(1.51);
      // Without lock, tiny iris explodes nasalBridgeHeightMm to the upper clamp (20mm)
      expect(sTinyUnlocked.nasalBridgeHeightMm).toBe(20);
      expect(sTinyLocked.nasalBridgeHeightMm).toBeLessThan(sTinyUnlocked.nasalBridgeHeightMm);
      expect(base.mmPerPx).toBeGreaterThan(0);
    });

    it("extracts & fuses side-profile depth samples and rejects median outliers", () => {
      const base = analyzeFrame(buildSyntheticFace(), 1000, 1000)!;
      const sample = extractSideProfileSample(base, base.mmPerPx);
      expect(sample.nasalBridgeHeightMm).toBeGreaterThanOrEqual(4);
      expect(sample.noseProjectionMm).toBeGreaterThanOrEqual(14);

      // Empty sideSamples returns frontal unchanged
      expect(mergeWithSideProfile(base.measurements, [])).toBe(base.measurements);

      const merged = mergeWithSideProfile(base.measurements, [
        { nasalBridgeHeightMm: 14.8, noseProjectionMm: 29.0, noseUnderLengthMm: 21.5, chinOffsetMm: -3.5, yawMagnitudeDeg: 52 },
        { nasalBridgeHeightMm: 4.0, noseProjectionMm: 14.0, noseUnderLengthMm: 13.0, chinOffsetMm: -20.0, yawMagnitudeDeg: 50 }, // outlier
        { nasalBridgeHeightMm: 15.2, noseProjectionMm: 29.6, noseUnderLengthMm: 22.0, chinOffsetMm: -4.0, yawMagnitudeDeg: 55 },
      ]);
      expect(merged.hasSideProfileScan).toBe(true);
      expect(merged.nasalBridgeHeightMm).toBeCloseTo(14.8, 1);
      expect(merged.nasalBridgeProfile).toBe("HIGH");
      expect(merged.noseProjectionProfile).toBe("PROMINENT");

      const outlier = {
        ...base.measurements,
        noseWidthMm: 58.0,
        jawWidthMm: 144.0,
        templeWidthMm: 170.0,
        intercanthalWidthMm: 45.0,
        facialSymmetryScore: 40.0,
      };
      const agg = aggregateFrontalSamples([
        base.measurements,
        base.measurements,
        outlier,
        base.measurements,
        base.measurements,
      ]);
      expect(agg.noseWidthMm).toBeCloseTo(base.measurements.noseWidthMm, 1);
      expect(agg.jawWidthMm).toBeCloseTo(base.measurements.jawWidthMm, 1);
      expect(agg.templeWidthMm).toBeCloseTo(base.measurements.templeWidthMm, 1);
      expect(agg.intercanthalWidthMm).toBeCloseTo(base.measurements.intercanthalWidthMm, 1);
      expect(agg.facialSymmetryScore).toBeCloseTo(base.measurements.facialSymmetryScore, 1);
      expect(agg.samplesAveraged).toBe(5);

      expect(() => aggregateFrontalSamples([])).toThrow();
    });
  });

  describe("Adversarial & Malformed Inputs", () => {
    it("returns null for empty landmarks, <468 landmarks, or non-positive/non-finite frame dimensions", () => {
      const valid = buildSyntheticFace();
      expect(analyzeFrame([], 1000, 1000)).toBeNull();
      expect(analyzeFrame(valid.slice(0, 467), 1000, 1000)).toBeNull();
      expect(analyzeFrame(valid, 0, 1000)).toBeNull();
      expect(analyzeFrame(valid, 1000, 0)).toBeNull();
      expect(analyzeFrame(valid, -640, 480)).toBeNull();
      expect(analyzeFrame(valid, Number.NaN, 1000)).toBeNull();
      expect(analyzeFrame(valid, 1000, Number.POSITIVE_INFINITY)).toBeNull();
    });

    it("rejects NaN/Infinity in required landmarks and degrades safely when iris landmarks are NaN", () => {
      const badRequired = buildSyntheticFace();
      badRequired[LM.NOSE_TIP] = { x: Number.NaN, y: 0.5, z: 0 };
      expect(analyzeFrame(badRequired, 1000, 1000)).toBeNull();

      const infRequired = buildSyntheticFace();
      infRequired[LM.FACE_LEFT_CHEEK] = { x: Number.POSITIVE_INFINITY, y: 0.5, z: 0 };
      expect(analyzeFrame(infRequired, 1000, 1000)).toBeNull();

      // Corrupt iris landmarks only — engine should fall back to eye-corner IPD cleanly
      const badIris = buildSyntheticFace();
      for (let i = LM.STANDARD_COUNT; i < LM.TOTAL_WITH_IRIS; i++) {
        badIris[i] = { x: Number.NaN, y: Number.POSITIVE_INFINITY, z: Number.NaN };
      }
      const res = analyzeFrame(badIris, 1000, 1000)!;
      expect(res).not.toBeNull();
      expect(res.irisDiameterPx).toBe(0);
      expect(Number.isFinite(res.mmPerPx)).toBe(true);
      expect(Number.isFinite(res.measurements.faceWidthMm)).toBe(true);
      expect(Number.isFinite(res.measurements.interpupillaryDistanceMm)).toBe(true);
    });

    it("clamps extreme yaw, pitch, and roll angles within physical bounds", () => {
      const lm = buildSyntheticFace();
      // Extreme roll (eyes almost vertical), extreme yaw (nose far past cheek), extreme pitch (nose below chin)
      lm[LM.LEFT_EYE_OUTER] = { x: 0.49, y: 0.1, z: 0 };
      lm[LM.RIGHT_EYE_OUTER] = { x: 0.50, y: 0.9, z: 0 };
      lm[LM.NOSE_TIP] = { x: 1.5, y: 2.0, z: 0 };

      const pose = computeHeadPose(lm, 1000, 1000);
      expect(pose.yawDeg).toBeGreaterThanOrEqual(-85);
      expect(pose.yawDeg).toBeLessThanOrEqual(85);
      expect(pose.pitchDeg).toBeGreaterThanOrEqual(-45);
      expect(pose.pitchDeg).toBeLessThanOrEqual(45);
      expect(pose.rollDeg).toBeGreaterThanOrEqual(-60);
      expect(pose.rollDeg).toBeLessThanOrEqual(60);
      expect(pose.isFrontAligned).toBe(false);
    });

    it("guards math helpers against non-finite values", () => {
      expect(dist2DPx({ x: Number.NaN, y: 0, z: 0 }, { x: 1, y: 1, z: 0 }, 100, 100)).toBe(0);
      expect(dist3DPx({ x: 0, y: 0, z: Number.POSITIVE_INFINITY }, { x: 1, y: 1, z: 0 }, 100, 100)).toBe(0);
      expect(midpoint({ x: Number.NaN, y: 0, z: 0 }, { x: 1, y: 1, z: 1 })).toEqual({ x: 0, y: 0, z: 0 });
      expect(median([Number.NaN, Number.POSITIVE_INFINITY])).toBe(0);
      expect(median([10, Number.NaN, 30, 20])).toBe(20);
      expect(computeIrisDiameterPx([], 1000, 1000)).toBe(0);
      expect(computeFacialSymmetryScore([], 1000, 1000)).toBe(0);
      expect(computeScaleMmPerPx(0, 0, DEFAULT_CALIBRATION_ANCHOR)).toEqual([0.25, 0.4]);
    });
  });
});
