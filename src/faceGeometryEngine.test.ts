import { describe, expect, it } from "vitest";
import {
  aggregateFrontalSamples,
  analyzeFrame,
  calibrateWithCard,
  extractSideProfileSample,
  mergeWithSideProfile,
  STANDARD_CARD_WIDTH_MM,
} from "./faceGeometryEngine";
import { LM } from "./landmarks";
import { Point3D } from "./types";

function buildSyntheticFace(opts?: {
  pxPerMm?: number;
  irisMm?: number;
  ipdMm?: number;
  noseWidthMm?: number;
  bridgeToChinDipMm?: number;
  mouthWidthMm?: number;
  faceWidthMm?: number;
}): Point3D[] {
  const pxPerMm = opts?.pxPerMm ?? 4;
  const irisMm = opts?.irisMm ?? 11.7;
  const ipdMm = opts?.ipdMm ?? 63;
  const noseWidthMm = opts?.noseWidthMm ?? 39;
  const bridgeToChinDipMm = opts?.bridgeToChinDipMm ?? 92;
  const mouthWidthMm = opts?.mouthWidthMm ?? 52;
  const faceWidthMm = opts?.faceWidthMm ?? 140;

  const pts: Point3D[] = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));
  const mmX = (v: number) => 0.5 + (v * pxPerMm) / 1000;
  const mmY = (v: number) => 0.45 + (v * pxPerMm) / 1000;
  const mmZ = (v: number) => -(v * pxPerMm) / 1000;

  const halfIpd = ipdMm / 2;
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

  pts[LM.LEFT_EYE_OUTER] = { x: mmX(-halfIpd - 14), y: mmY(0), z: 0 };
  pts[LM.LEFT_EYE_INNER] = { x: mmX(-halfIpd + 14), y: mmY(0), z: 0 };
  pts[LM.RIGHT_EYE_INNER] = { x: mmX(halfIpd - 14), y: mmY(0), z: 0 };
  pts[LM.RIGHT_EYE_OUTER] = { x: mmX(halfIpd + 14), y: mmY(0), z: 0 };

  pts[LM.NASION_BRIDGE] = { x: mmX(0), y: mmY(0), z: mmZ(10.5) };
  pts[LM.UPPER_BRIDGE] = { x: mmX(0), y: mmY(6), z: mmZ(10.5) };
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
  return pts;
}

describe("FitScan 3D Face Geometry Engine", () => {
  it("recovers exact millimeter facial dimensions from iris auto-calibration", () => {
    const lm = buildSyntheticFace({
      ipdMm: 64,
      noseWidthMm: 40,
      bridgeToChinDipMm: 94,
      mouthWidthMm: 54,
      faceWidthMm: 142,
    });
    const res = analyzeFrame(lm, 1000, 1000)!;
    expect(res).not.toBeNull();
    expect(res.measurements.interpupillaryDistanceMm).toBeCloseTo(64, 0);
    expect(res.measurements.noseWidthMm).toBeCloseTo(40, 0);
    expect(res.measurements.noseBridgeToChinDipMm).toBeCloseTo(94, 0);
    expect(res.measurements.faceWidthMm).toBeCloseTo(142, 0);
    expect(res.isReadyForFrontCapture).toBe(true);
  });

  it("handles horizontally mirrored front cameras without wrapping roll angle", () => {
    const lm = buildSyntheticFace();
    const mirrored = lm.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z }));
    const res = analyzeFrame(mirrored, 1000, 1000)!;
    expect(Math.abs(res.headPose.rollDeg)).toBeLessThan(1);
    expect(res.isReadyForFrontCapture).toBe(true);
  });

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

  it("guards iris scale against blinks/squints without inflating nose mm", () => {
    const normal = buildSyntheticFace({ noseWidthMm: 39.0, bridgeToChinDipMm: 92.0 });
    const squinting = normal.map((p) => ({ ...p }));
    squinting[LM.LEFT_IRIS_TOP] = { ...squinting[LM.LEFT_IRIS_CENTER], y: squinting[LM.LEFT_IRIS_CENTER].y - 0.008 };
    squinting[LM.LEFT_IRIS_BOTTOM] = { ...squinting[LM.LEFT_IRIS_CENTER], y: squinting[LM.LEFT_IRIS_CENTER].y + 0.008 };
    squinting[LM.RIGHT_IRIS_TOP] = { ...squinting[LM.RIGHT_IRIS_CENTER], y: squinting[LM.RIGHT_IRIS_CENTER].y - 0.008 };
    squinting[LM.RIGHT_IRIS_BOTTOM] = { ...squinting[LM.RIGHT_IRIS_CENTER], y: squinting[LM.RIGHT_IRIS_CENTER].y + 0.008 };

    const aNormal = analyzeFrame(normal, 1000, 1000)!;
    const aSquint = analyzeFrame(squinting, 1000, 1000)!;
    expect(Math.abs(aNormal.measurements.noseWidthMm - aSquint.measurements.noseWidthMm)).toBeLessThan(0.8);
    expect(Math.abs(aNormal.measurements.noseBridgeToChinDipMm - aSquint.measurements.noseBridgeToChinDipMm)).toBeLessThan(1.5);
  });

  it("extracts & fuses side-profile depth samples and rejects median outliers", () => {
    const base = analyzeFrame(buildSyntheticFace(), 1000, 1000)!;
    const sample = extractSideProfileSample(base, base.mmPerPx);
    expect(sample.nasalBridgeHeightMm).toBeGreaterThanOrEqual(4);
    expect(sample.noseProjectionMm).toBeGreaterThanOrEqual(14);

    const merged = mergeWithSideProfile(base.measurements, [
      { nasalBridgeHeightMm: 14.8, noseProjectionMm: 29.0, noseUnderLengthMm: 21.5, chinOffsetMm: -3.5, yawMagnitudeDeg: 52 },
      { nasalBridgeHeightMm: 15.2, noseProjectionMm: 29.6, noseUnderLengthMm: 22.0, chinOffsetMm: -4.0, yawMagnitudeDeg: 55 },
    ]);
    expect(merged.hasSideProfileScan).toBe(true);
    expect(merged.nasalBridgeProfile).toBe("HIGH");
    expect(merged.noseProjectionProfile).toBe("PROMINENT");

    const outlier = { ...base.measurements, noseWidthMm: 58.0 };
    const agg = aggregateFrontalSamples([
      base.measurements,
      base.measurements,
      outlier,
      base.measurements,
      base.measurements,
    ]);
    expect(agg.noseWidthMm).toBeCloseTo(base.measurements.noseWidthMm, 1);
    expect(agg.samplesAveraged).toBe(5);
  });
});
