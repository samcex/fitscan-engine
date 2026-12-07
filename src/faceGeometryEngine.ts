import {
  CalibrationAnchor,
  CalibrationMethod,
  ChinProfile,
  DEFAULT_CALIBRATION_ANCHOR,
  FaceMeasurements,
  HeadPose,
  LiveFaceAnalysis,
  NasalBridgeProfile,
  NoseProjectionProfile,
  Point3D,
  SideProfileSample,
} from "./types.js";
import { LM } from "./landmarks.js";

/** Mean human horizontal visible iris diameter (HVID) in millimeters. */
export const DEFAULT_IRIS_DIAMETER_MM = 11.7;
/** Mean adult interpupillary distance (IPD) in millimeters. */
export const DEFAULT_IPD_MM = 63.0;
/** ISO/IEC 7810 ID-1 standard credit/ID card width in millimeters. */
export const STANDARD_CARD_WIDTH_MM = 85.6;
/** ISO/IEC 7810 ID-1 standard credit/ID card height in millimeters. */
export const STANDARD_CARD_HEIGHT_MM = 53.98;

const clamp = (v: number, min: number, max: number) => {
  if (!Number.isFinite(v)) return min;
  return Math.max(min, Math.min(max, v));
};
const round1 = (v: number) => (Number.isFinite(v) ? Math.round(v * 10) / 10 : 0);

function isFinitePoint(p: Point3D | undefined | null): p is Point3D {
  return (
    p != null &&
    Number.isFinite(p.x) &&
    Number.isFinite(p.y) &&
    Number.isFinite(p.z)
  );
}

const REQUIRED_LANDMARK_INDICES: readonly number[] = [
  LM.NASION_BRIDGE,
  LM.UPPER_BRIDGE,
  LM.NOSE_TIP,
  LM.SUBNASALE,
  LM.LEFT_ALARE,
  LM.RIGHT_ALARE,
  LM.LEFT_NOSTRIL_RIM,
  LM.RIGHT_NOSTRIL_RIM,
  LM.LEFT_BRIDGE_WALL,
  LM.RIGHT_BRIDGE_WALL,
  LM.MOUTH_LEFT,
  LM.MOUTH_RIGHT,
  LM.MENTOLABIAL_DIP,
  LM.CHIN_PROMINENCE,
  LM.CHIN_BOTTOM,
  LM.LEFT_EYE_OUTER,
  LM.LEFT_EYE_INNER,
  LM.RIGHT_EYE_INNER,
  LM.RIGHT_EYE_OUTER,
  LM.FOREHEAD_TOP,
  LM.FACE_LEFT_CHEEK,
  LM.FACE_RIGHT_CHEEK,
  LM.TEMPLE_LEFT,
  LM.TEMPLE_RIGHT,
  LM.JAW_LEFT,
  LM.JAW_RIGHT,
];

function hasValidRequiredLandmarks(lm: Point3D[]): boolean {
  for (let i = 0; i < REQUIRED_LANDMARK_INDICES.length; i++) {
    if (!isFinitePoint(lm[REQUIRED_LANDMARK_INDICES[i]])) return false;
  }
  return true;
}

export function dist2DPx(a: Point3D, b: Point3D, w: number, h: number): number {
  if (!isFinitePoint(a) || !isFinitePoint(b) || !Number.isFinite(w) || !Number.isFinite(h)) {
    return 0;
  }
  const d = Math.hypot((a.x - b.x) * w, (a.y - b.y) * h);
  return Number.isFinite(d) ? d : 0;
}

export function dist3DPx(a: Point3D, b: Point3D, w: number, h: number): number {
  if (!isFinitePoint(a) || !isFinitePoint(b) || !Number.isFinite(w) || !Number.isFinite(h)) {
    return 0;
  }
  const dx = (a.x - b.x) * w;
  const dy = (a.y - b.y) * h;
  const dz = (a.z - b.z) * w;
  const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
  return Number.isFinite(d) ? d : 0;
}

export function midpoint(a: Point3D, b: Point3D): Point3D {
  if (!isFinitePoint(a) || !isFinitePoint(b)) {
    return { x: 0, y: 0, z: 0 };
  }
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 };
}

export function median(values: number[]): number {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return 0;
  const s = [...finite].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

export function classifyNasalBridge(bridgeHeightMm: number): NasalBridgeProfile {
  const h = Number.isFinite(bridgeHeightMm) ? bridgeHeightMm : 10;
  if (h < 7.8) return "LOW";
  if (h <= 12.2) return "MEDIUM";
  return "HIGH";
}

export function classifyNoseProjection(projectionMm: number): NoseProjectionProfile {
  const p = Number.isFinite(projectionMm) ? projectionMm : 22;
  if (p < 19.5) return "COMPACT";
  if (p <= 26.5) return "STANDARD";
  return "PROMINENT";
}

export function classifyChinProfile(chinOffsetMm: number): ChinProfile {
  const c = Number.isFinite(chinOffsetMm) ? chinOffsetMm : -5;
  if (c < -9.5) return "RECESSED";
  if (c <= -1.5) return "BALANCED";
  return "PROMINENT";
}

/**
 * Computes a 0–100 bilateral facial symmetry score comparing perpendicular distances
 * of outer eyes, cheeks, nasal alae, and mouth corners to the nasion–chin facial midline.
 */
export function computeFacialSymmetryScore(lm: Point3D[], w: number, h: number): number {
  if (!Array.isArray(lm) || !Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return 0;
  }
  const midTop = lm[LM.NASION_BRIDGE];
  const midBot = lm[LM.CHIN_BOTTOM];
  if (!isFinitePoint(midTop) || !isFinitePoint(midBot)) return 0;

  const topX = midTop.x * w;
  const topY = midTop.y * h;
  const axisX = (midBot.x - midTop.x) * w;
  const axisY = (midBot.y - midTop.y) * h;
  const axisLen = Math.hypot(axisX, axisY);
  if (!Number.isFinite(axisLen) || axisLen < 1e-3) return 0;

  const ux = axisX / axisLen;
  const uy = axisY / axisLen;

  const perpDist = (p: Point3D): number =>
    Math.abs((p.x * w - topX) * uy - (p.y * h - topY) * ux);

  const pairs: readonly [number, number][] = [
    [LM.LEFT_EYE_OUTER, LM.RIGHT_EYE_OUTER],
    [LM.FACE_LEFT_CHEEK, LM.FACE_RIGHT_CHEEK],
    [LM.LEFT_ALARE, LM.RIGHT_ALARE],
    [LM.MOUTH_LEFT, LM.MOUTH_RIGHT],
  ];

  let asymSum = 0;
  let validPairs = 0;
  for (const [lIdx, rIdx] of pairs) {
    const lPt = lm[lIdx];
    const rPt = lm[rIdx];
    if (!isFinitePoint(lPt) || !isFinitePoint(rPt)) continue;
    const dL = perpDist(lPt);
    const dR = perpDist(rPt);
    const denom = dL + dR;
    if (denom > 1e-4) {
      asymSum += Math.abs(dL - dR) / denom;
      validPairs++;
    }
  }

  if (validPairs === 0) return 0;
  const avgAsym = asymSum / validPairs;
  return round1(clamp((1 - avgAsym) * 100, 0, 100));
}

export function computeHeadPose(lm: Point3D[], w: number, h: number): HeadPose {
  if (
    !Array.isArray(lm) ||
    !Number.isFinite(w) ||
    !Number.isFinite(h) ||
    w <= 0 ||
    h <= 0
  ) {
    return {
      yawDeg: 0,
      pitchDeg: 0,
      rollDeg: 0,
      isFrontAligned: false,
      isSideProfileAligned: false,
    };
  }

  const eyeA = lm[LM.LEFT_EYE_OUTER];
  const eyeB = lm[LM.RIGHT_EYE_OUTER];
  const cheekA = lm[LM.FACE_LEFT_CHEEK];
  const cheekB = lm[LM.FACE_RIGHT_CHEEK];
  const noseTip = lm[LM.NOSE_TIP];
  const nasion = lm[LM.NASION_BRIDGE];
  const chin = lm[LM.CHIN_BOTTOM];

  if (
    !isFinitePoint(eyeA) ||
    !isFinitePoint(eyeB) ||
    !isFinitePoint(cheekA) ||
    !isFinitePoint(cheekB) ||
    !isFinitePoint(noseTip) ||
    !isFinitePoint(nasion) ||
    !isFinitePoint(chin)
  ) {
    return {
      yawDeg: 0,
      pitchDeg: 0,
      rollDeg: 0,
      isFrontAligned: false,
      isSideProfileAligned: false,
    };
  }

  // Always order leftmost -> rightmost in screen space so mirrored front cameras never wrap atan2 to ±180°
  const eyeL = eyeA.x <= eyeB.x ? eyeA : eyeB;
  const eyeR = eyeA.x <= eyeB.x ? eyeB : eyeA;

  const cheekL = cheekA.x <= cheekB.x ? cheekA : cheekB;
  const cheekR = cheekA.x <= cheekB.x ? cheekB : cheekA;

  const rollDeg = clamp(
    (Math.atan2((eyeR.y - eyeL.y) * h, Math.max((eyeR.x - eyeL.x) * w, 1)) * 180) / Math.PI,
    -60,
    60
  );

  const leftDist = Math.abs(noseTip.x - cheekL.x);
  const rightDist = Math.abs(cheekR.x - noseTip.x);
  const totalSpan = Math.max(leftDist + rightDist, 1e-4);
  const asymmetry = clamp((leftDist - rightDist) / totalSpan, -1, 1);
  const yawDeg = clamp(asymmetry * 78, -85, 85);

  const faceVert = Math.max((chin.y - nasion.y) * h, 1);
  const noseVertRatio = ((noseTip.y - nasion.y) * h) / faceVert;
  const pitchDeg = clamp((0.37 - noseVertRatio) * 95, -45, 45);

  const isFrontAligned =
    Math.abs(yawDeg) <= 16 && Math.abs(pitchDeg) <= 24 && Math.abs(rollDeg) <= 14;
  const isSideProfileAligned =
    Math.abs(yawDeg) >= 24 &&
    Math.abs(yawDeg) <= 78 &&
    Math.abs(pitchDeg) <= 26 &&
    Math.abs(rollDeg) <= 18;

  return { yawDeg, pitchDeg, rollDeg, isFrontAligned, isSideProfileAligned };
}

/**
 * Computes iris diameter in pixels with a blink/squint guard:
 * rejects vertically compressed eyelid heights (<78% of horizontal HVID) so blinks never inflate mm/px.
 */
export function computeIrisDiameterPx(lm: Point3D[], w: number, h: number): number {
  if (
    !Array.isArray(lm) ||
    lm.length < LM.TOTAL_WITH_IRIS ||
    !Number.isFinite(w) ||
    !Number.isFinite(h) ||
    w <= 0 ||
    h <= 0
  ) {
    return 0;
  }
  const leftH = dist2DPx(lm[LM.LEFT_IRIS_RIGHT], lm[LM.LEFT_IRIS_LEFT], w, h);
  const leftV = dist2DPx(lm[LM.LEFT_IRIS_TOP], lm[LM.LEFT_IRIS_BOTTOM], w, h);
  const rightH = dist2DPx(lm[LM.RIGHT_IRIS_RIGHT], lm[LM.RIGHT_IRIS_LEFT], w, h);
  const rightV = dist2DPx(lm[LM.RIGHT_IRIS_TOP], lm[LM.RIGHT_IRIS_BOTTOM], w, h);
  const horiz = [leftH, rightH].filter((v) => Number.isFinite(v) && v > 2);
  const maxH = horiz.length ? Math.max(...horiz) : 0;
  const vert = [leftV, rightV].filter(
    (v) => Number.isFinite(v) && v > 2 && (maxH === 0 || v >= maxH * 0.78)
  );
  const candidates = [...horiz, ...vert];
  return candidates.length ? median(candidates) : 0;
}

export function computeIpdPx(lm: Point3D[], w: number, h: number, hasIris: boolean): number {
  if (!Array.isArray(lm) || !Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return 0;
  }
  if (hasIris && lm.length >= LM.TOTAL_WITH_IRIS) {
    const irisIpd = dist2DPx(lm[LM.LEFT_IRIS_CENTER], lm[LM.RIGHT_IRIS_CENTER], w, h);
    if (irisIpd > 0) return irisIpd;
  }
  const leftEyeMid = midpoint(lm[LM.LEFT_EYE_OUTER], lm[LM.LEFT_EYE_INNER]);
  const rightEyeMid = midpoint(lm[LM.RIGHT_EYE_INNER], lm[LM.RIGHT_EYE_OUTER]);
  return dist2DPx(leftEyeMid, rightEyeMid, w, h);
}

export function computeScaleMmPerPx(
  irisPx: number,
  ipdPx: number,
  anchor: CalibrationAnchor
): [number, number] {
  const targetIrisMm =
    Number.isFinite(anchor.personalIrisDiameterMm) && anchor.personalIrisDiameterMm > 0
      ? anchor.personalIrisDiameterMm
      : DEFAULT_IRIS_DIAMETER_MM;
  const targetIpdMm =
    anchor.personalIpdMm != null && Number.isFinite(anchor.personalIpdMm) && anchor.personalIpdMm > 0
      ? anchor.personalIpdMm
      : DEFAULT_IPD_MM;
  const irisValid = Number.isFinite(irisPx) && irisPx >= 5;
  const ipdValid = Number.isFinite(ipdPx) && ipdPx >= 25;

  if (irisValid && ipdValid) {
    const ratio = ipdPx / irisPx;
    const mmFromIris = targetIrisMm / irisPx;
    const mmFromIpd = targetIpdMm / ipdPx;

    if (anchor.method === "CARD_CALIBRATED" && anchor.personalIpdMm != null) {
      return [mmFromIpd * 0.7 + mmFromIris * 0.3, 0.94];
    }
    if (ratio >= 4.4 && ratio <= 6.8) {
      return [mmFromIris * 0.85 + mmFromIpd * 0.15, 0.84];
    }
    return [mmFromIpd * 0.65 + mmFromIris * 0.35, 0.7];
  }
  if (irisValid) return [targetIrisMm / irisPx, 0.8];
  if (ipdValid) return [targetIpdMm / ipdPx, 0.72];
  return [0.25, 0.4];
}

function extractFrontalMeasurements(
  lm: Point3D[],
  w: number,
  h: number,
  mmPerPx: number,
  headPose: HeadPose,
  calibrationMethod: CalibrationMethod,
  baseConfidence: number,
  hasIris: boolean
): FaceMeasurements {
  const safeMmPerPx = Number.isFinite(mmPerPx) && mmPerPx > 0 ? mmPerPx : 0.25;
  const yawRad = (Math.min(Math.abs(headPose.yawDeg), 28) * Math.PI) / 180;
  const pitchRad = (Math.min(Math.abs(headPose.pitchDeg), 28) * Math.PI) / 180;
  const horizCorr = clamp(1 / Math.cos(yawRad), 1.0, 1.14);
  const vertCorr = clamp(1 / Math.cos(pitchRad), 1.0, 1.14);

  const nasion = lm[LM.NASION_BRIDGE];
  const upperBridge = lm[LM.UPPER_BRIDGE];
  const noseTip = lm[LM.NOSE_TIP];
  const subnasale = lm[LM.SUBNASALE];
  const leftAlare = lm[LM.LEFT_ALARE];
  const rightAlare = lm[LM.RIGHT_ALARE];
  const leftRim = lm[LM.LEFT_NOSTRIL_RIM];
  const rightRim = lm[LM.RIGHT_NOSTRIL_RIM];
  const leftBridge = lm[LM.LEFT_BRIDGE_WALL];
  const rightBridge = lm[LM.RIGHT_BRIDGE_WALL];
  const mouthLeft = lm[LM.MOUTH_LEFT];
  const mouthRight = lm[LM.MOUTH_RIGHT];
  const chinDip = lm[LM.MENTOLABIAL_DIP];
  const chinBottom = lm[LM.CHIN_BOTTOM];
  const chinProm = lm[LM.CHIN_PROMINENCE];
  const forehead = lm[LM.FOREHEAD_TOP];
  const leftCheek = lm[LM.FACE_LEFT_CHEEK];
  const rightCheek = lm[LM.FACE_RIGHT_CHEEK];
  const leftEyeInner = lm[LM.LEFT_EYE_INNER];
  const rightEyeInner = lm[LM.RIGHT_EYE_INNER];
  const jawLeft = lm[LM.JAW_LEFT];
  const jawRight = lm[LM.JAW_RIGHT];
  const templeLeft = lm[LM.TEMPLE_LEFT];
  const templeRight = lm[LM.TEMPLE_RIGHT];
  const eyeInnerMid = midpoint(leftEyeInner, rightEyeInner);
  const alareMid = midpoint(leftAlare, rightAlare);

  const alareSpanPx = Math.max(
    dist2DPx(leftAlare, rightAlare, w, h),
    dist2DPx(leftRim, rightRim, w, h)
  );
  const noseWidthMm = clamp(alareSpanPx * safeMmPerPx * horizCorr, 22, 62);
  const bridgeToChinDipMm = clamp(dist2DPx(nasion, chinDip, w, h) * safeMmPerPx * vertCorr, 65, 125);
  const bridgeToSubnasaleMm = clamp(dist2DPx(nasion, subnasale, w, h) * safeMmPerPx * vertCorr, 36, 74);
  const noseUnderLengthMm = clamp(dist3DPx(subnasale, noseTip, w, h) * safeMmPerPx, 13, 30);
  const noseProjectionMm = clamp(dist3DPx(alareMid, noseTip, w, h) * safeMmPerPx, 14, 36);
  const nasalBridgeHeightMm = clamp(Math.abs(upperBridge.z - eyeInnerMid.z) * w * safeMmPerPx, 4.5, 19);
  const noseBridgeWidthMm = clamp(dist2DPx(leftBridge, rightBridge, w, h) * safeMmPerPx * horizCorr, 12, 34);
  const mouthWidthMm = clamp(dist2DPx(mouthLeft, mouthRight, w, h) * safeMmPerPx * horizCorr, 36, 74);
  const subnasaleToChinDipMm = clamp(dist2DPx(subnasale, chinDip, w, h) * safeMmPerPx * vertCorr, 26, 60);
  const faceWidthMm = clamp(dist2DPx(leftCheek, rightCheek, w, h) * safeMmPerPx * horizCorr, 110, 175);
  const faceHeightMm = clamp(dist2DPx(forehead, chinBottom, w, h) * safeMmPerPx * vertCorr, 145, 235);
  const ipdMm = clamp(computeIpdPx(lm, w, h, hasIris) * safeMmPerPx * horizCorr, 48, 78);
  const intercanthalWidthMm = clamp(
    dist2DPx(leftEyeInner, rightEyeInner, w, h) * safeMmPerPx * horizCorr,
    22,
    46
  );
  const jawWidthMm = clamp(
    dist2DPx(jawLeft, jawRight, w, h) * safeMmPerPx * horizCorr,
    80,
    145
  );
  const templeWidthMm = clamp(
    dist2DPx(templeLeft, templeRight, w, h) * safeMmPerPx * horizCorr,
    105,
    175
  );
  const facialSymmetryScore = computeFacialSymmetryScore(lm, w, h);
  const chinZDeltaMm = (subnasale.z - chinProm.z) * w * safeMmPerPx;

  return {
    noseWidthMm: round1(noseWidthMm),
    noseBridgeToChinDipMm: round1(bridgeToChinDipMm),
    noseBridgeToSubnasaleMm: round1(bridgeToSubnasaleMm),
    noseUnderLengthMm: round1(noseUnderLengthMm),
    noseProjectionMm: round1(noseProjectionMm),
    nasalBridgeHeightMm: round1(nasalBridgeHeightMm),
    noseBridgeWidthMm: round1(noseBridgeWidthMm),
    mouthWidthMm: round1(mouthWidthMm),
    subnasaleToChinDipMm: round1(subnasaleToChinDipMm),
    faceWidthMm: round1(faceWidthMm),
    faceHeightMm: round1(faceHeightMm),
    interpupillaryDistanceMm: round1(ipdMm),
    intercanthalWidthMm: round1(intercanthalWidthMm),
    jawWidthMm: round1(jawWidthMm),
    templeWidthMm: round1(templeWidthMm),
    facialSymmetryScore: round1(facialSymmetryScore),
    nasalBridgeProfile: classifyNasalBridge(nasalBridgeHeightMm),
    noseProjectionProfile: classifyNoseProjection(noseProjectionMm),
    chinProfile: classifyChinProfile(chinZDeltaMm),
    hasSideProfileScan: false,
    calibrationMethod,
    confidenceScore: clamp(baseConfidence, 0, 1),
    samplesAveraged: 1,
    timestampMs: Date.now(),
  };
}

function buildFrontGuidance(pose: HeadPose, faceWidthRatio: number, isCentered: boolean): string {
  if (faceWidthRatio < 0.26) return "Move a bit closer to the camera";
  if (faceWidthRatio > 0.84) return "Move slightly back from the camera";
  if (!isCentered) return "Center your face inside the oval";
  if (Math.abs(pose.yawDeg) > 16) return pose.yawDeg > 0 ? "Turn head slightly left" : "Turn head slightly right";
  if (Math.abs(pose.pitchDeg) > 24) return pose.pitchDeg > 0 ? "Lower your chin slightly" : "Lift your chin slightly";
  if (Math.abs(pose.rollDeg) > 14) return "Keep your head level";
  return "Hold still — auto-capturing...";
}

/**
 * Analyzes a single 478-landmark frame and returns head pose, scale calibration,
 * millimeter facial measurements, and live UX framing guidance.
 */
export function analyzeFrame(
  landmarks: Point3D[],
  frameWidth: number,
  frameHeight: number,
  anchor: CalibrationAnchor = DEFAULT_CALIBRATION_ANCHOR,
  viewportWidth?: number,
  viewportHeight?: number
): LiveFaceAnalysis | null {
  if (
    !Array.isArray(landmarks) ||
    landmarks.length < LM.STANDARD_COUNT ||
    !Number.isFinite(frameWidth) ||
    !Number.isFinite(frameHeight) ||
    frameWidth <= 0 ||
    frameHeight <= 0 ||
    !hasValidRequiredLandmarks(landmarks)
  ) {
    return null;
  }

  const hasIris = landmarks.length >= LM.TOTAL_WITH_IRIS;
  const headPose = computeHeadPose(landmarks, frameWidth, frameHeight);
  const irisPx = hasIris ? computeIrisDiameterPx(landmarks, frameWidth, frameHeight) : 0;
  const ipdPx = computeIpdPx(landmarks, frameWidth, frameHeight, hasIris);
  const [mmPerPx, scaleConfidence] = computeScaleMmPerPx(irisPx, ipdPx, anchor);

  const measurements = extractFrontalMeasurements(
    landmarks,
    frameWidth,
    frameHeight,
    mmPerPx,
    headPose,
    anchor.method,
    scaleConfidence,
    hasIris
  );

  const leftCheek = landmarks[LM.FACE_LEFT_CHEEK];
  const rightCheek = landmarks[LM.FACE_RIGHT_CHEEK];
  const noseTip = landmarks[LM.NOSE_TIP];

  let faceWidthRatio = Math.abs(rightCheek.x - leftCheek.x);
  let visibleNoseX = noseTip.x;
  let visibleNoseY = noseTip.y;
  if (
    viewportWidth != null &&
    viewportHeight != null &&
    Number.isFinite(viewportWidth) &&
    Number.isFinite(viewportHeight) &&
    viewportWidth > 0 &&
    viewportHeight > 0
  ) {
    const coverScale = Math.max(viewportWidth / frameWidth, viewportHeight / frameHeight);
    const ox = (viewportWidth - frameWidth * coverScale) / 2;
    const oy = (viewportHeight - frameHeight * coverScale) / 2;
    const leftScreenX = leftCheek.x * frameWidth * coverScale + ox;
    const rightScreenX = rightCheek.x * frameWidth * coverScale + ox;
    faceWidthRatio = Math.abs(rightScreenX - leftScreenX) / viewportWidth;
    visibleNoseX = (noseTip.x * frameWidth * coverScale + ox) / viewportWidth;
    visibleNoseY = (noseTip.y * frameHeight * coverScale + oy) / viewportHeight;
  }

  const isDistanceGood = faceWidthRatio >= 0.26 && faceWidthRatio <= 0.84;
  const isCentered =
    visibleNoseX >= 0.20 && visibleNoseX <= 0.80 && visibleNoseY >= 0.18 && visibleNoseY <= 0.80;

  return {
    landmarks,
    frameWidth,
    frameHeight,
    headPose,
    faceWidthRatio,
    irisDiameterPx: irisPx,
    ipdPx,
    mmPerPx,
    measurements,
    guidanceMessage: buildFrontGuidance(headPose, faceWidthRatio, isCentered),
    isDistanceGood,
    isCentered,
    isReadyForFrontCapture: headPose.isFrontAligned && isDistanceGood && isCentered && mmPerPx > 0,
    isReadyForSideCapture: headPose.isSideProfileAligned && isDistanceGood && mmPerPx > 0,
  };
}

/**
 * Calibrates personal iris diameter & IPD using a standard ISO/IEC 7810 ID-1 card (85.6 mm).
 */
export function calibrateWithCard(
  cardWidthPx: number,
  frameAnalysis: LiveFaceAnalysis
): { anchor: CalibrationAnchor; measurements: FaceMeasurements } {
  const safeCardPx = Number.isFinite(cardWidthPx) ? Math.max(cardWidthPx, 30) : 30;
  const mmPerPx = STANDARD_CARD_WIDTH_MM / safeCardPx;

  const derivedIrisMm =
    Number.isFinite(frameAnalysis.irisDiameterPx) && frameAnalysis.irisDiameterPx > 4
      ? clamp(frameAnalysis.irisDiameterPx * mmPerPx, 10.2, 13.4)
      : DEFAULT_IRIS_DIAMETER_MM;
  const derivedIpdMm =
    Number.isFinite(frameAnalysis.ipdPx) && frameAnalysis.ipdPx > 20
      ? clamp(frameAnalysis.ipdPx * mmPerPx, 51, 76)
      : null;

  const anchor: CalibrationAnchor = {
    method: "CARD_CALIBRATED",
    personalIrisDiameterMm: derivedIrisMm,
    personalIpdMm: derivedIpdMm,
    cardWidthPx: safeCardPx,
    mmPerPxAtCalibration: mmPerPx,
  };

  const measurements = extractFrontalMeasurements(
    frameAnalysis.landmarks,
    frameAnalysis.frameWidth,
    frameAnalysis.frameHeight,
    mmPerPx,
    frameAnalysis.headPose,
    "CARD_CALIBRATED",
    0.95,
    frameAnalysis.landmarks.length >= LM.TOTAL_WITH_IRIS
  );

  return { anchor, measurements };
}

/**
 * Extracts depth metrics (nasal bridge height, nose projection, under-nose length, chin offset)
 * during a 24°–78° side-profile turn, using the unoccluded near-camera iris anchored to frontal mm/px.
 */
export function extractSideProfileSample(
  analysis: LiveFaceAnalysis,
  lockedFrontalMmPerPx?: number | null
): SideProfileSample {
  const lm = analysis.landmarks;
  const w = analysis.frameWidth;
  const h = analysis.frameHeight;

  let nearEyeMmPerPx =
    Number.isFinite(analysis.mmPerPx) && analysis.mmPerPx > 0 ? analysis.mmPerPx : 0.25;
  if (lm.length >= LM.TOTAL_WITH_IRIS) {
    const leftD = Math.max(
      dist2DPx(lm[LM.LEFT_IRIS_RIGHT], lm[LM.LEFT_IRIS_LEFT], w, h),
      dist2DPx(lm[LM.LEFT_IRIS_TOP], lm[LM.LEFT_IRIS_BOTTOM], w, h)
    );
    const rightD = Math.max(
      dist2DPx(lm[LM.RIGHT_IRIS_RIGHT], lm[LM.RIGHT_IRIS_LEFT], w, h),
      dist2DPx(lm[LM.RIGHT_IRIS_TOP], lm[LM.RIGHT_IRIS_BOTTOM], w, h)
    );
    const nearIrisPx = Math.max(leftD, rightD);
    if (Number.isFinite(nearIrisPx) && nearIrisPx >= 5) {
      nearEyeMmPerPx = DEFAULT_IRIS_DIAMETER_MM / nearIrisPx;
    }
  }
  const hasLockedScale =
    lockedFrontalMmPerPx != null &&
    Number.isFinite(lockedFrontalMmPerPx) &&
    lockedFrontalMmPerPx > 0;
  const mmPerPx = hasLockedScale
    ? clamp(
        lockedFrontalMmPerPx * 0.7 + nearEyeMmPerPx * 0.3,
        lockedFrontalMmPerPx * 0.8,
        lockedFrontalMmPerPx * 1.2
      )
    : nearEyeMmPerPx;

  const yawMag = Number.isFinite(analysis.headPose.yawDeg) ? Math.abs(analysis.headPose.yawDeg) : 45;
  const yawRad = (yawMag * Math.PI) / 180;
  const sinYaw = clamp(Math.sin(yawRad), 0.55, 0.96);

  const noseTip = lm[LM.NOSE_TIP];
  const subnasale = lm[LM.SUBNASALE];
  const upperBridge = lm[LM.UPPER_BRIDGE];
  const eyeInnerMid = midpoint(lm[LM.LEFT_EYE_INNER], lm[LM.RIGHT_EYE_INNER]);
  const alareMid = midpoint(lm[LM.LEFT_ALARE], lm[LM.RIGHT_ALARE]);
  const chinProminence = lm[LM.CHIN_PROMINENCE];

  const tipFromSubnasaleXMm = (Math.abs(noseTip.x - subnasale.x) * w * mmPerPx) / sinYaw;
  const tipFromAlareXMm = (Math.abs(noseTip.x - alareMid.x) * w * mmPerPx) / sinYaw;
  const bridgeProminenceXMm = (Math.abs(upperBridge.x - eyeInnerMid.x) * w * mmPerPx) / sinYaw;

  const underLen3DMm = dist3DPx(subnasale, noseTip, w, h) * mmPerPx;
  const proj3DMm = dist3DPx(alareMid, noseTip, w, h) * mmPerPx;
  const bridge3DMm = Math.abs(upperBridge.z - eyeInnerMid.z) * w * mmPerPx;

  const facingSign = noseTip.x >= subnasale.x ? 1 : -1;
  const chinDeltaMm = ((chinProminence.x - subnasale.x) * facingSign * w * mmPerPx) / sinYaw;

  return {
    nasalBridgeHeightMm: clamp(bridgeProminenceXMm * 0.65 + bridge3DMm * 0.35, 4, 20),
    noseProjectionMm: clamp(tipFromAlareXMm * 0.6 + proj3DMm * 0.4, 14, 36),
    noseUnderLengthMm: clamp(tipFromSubnasaleXMm * 0.55 + underLen3DMm * 0.45, 13, 30),
    chinOffsetMm: clamp(chinDeltaMm, -22, 14),
    yawMagnitudeDeg: yawMag,
  };
}

export function mergeWithSideProfile(
  frontal: FaceMeasurements,
  sideSamples: SideProfileSample[]
): FaceMeasurements {
  if (sideSamples.length === 0) return frontal;
  const bridgeHeight = median(sideSamples.map((s) => s.nasalBridgeHeightMm));
  const projection = median(sideSamples.map((s) => s.noseProjectionMm));
  const underLength = median(sideSamples.map((s) => s.noseUnderLengthMm));
  const chinOffset = median(sideSamples.map((s) => s.chinOffsetMm));
  const refinedUnderLength = clamp(underLength * 0.7 + frontal.noseUnderLengthMm * 0.3, 13, 30);

  return {
    ...frontal,
    nasalBridgeHeightMm: round1(bridgeHeight),
    noseProjectionMm: round1(projection),
    noseUnderLengthMm: round1(refinedUnderLength),
    nasalBridgeProfile: classifyNasalBridge(bridgeHeight),
    noseProjectionProfile: classifyNoseProjection(projection),
    chinProfile: classifyChinProfile(chinOffset),
    hasSideProfileScan: true,
    confidenceScore: Math.min(0.98, frontal.confidenceScore + 0.06),
  };
}

/**
 * Computes robust per-metric median across N frontal frames to reject transient jitter/outliers.
 */
export function aggregateFrontalSamples(samples: FaceMeasurements[]): FaceMeasurements {
  if (samples.length === 0) {
    throw new Error("Cannot aggregate empty sample list");
  }
  if (samples.length === 1) return samples[0];
  const last = samples[samples.length - 1];
  const bridgeH = round1(median(samples.map((s) => s.nasalBridgeHeightMm)));
  const proj = round1(median(samples.map((s) => s.noseProjectionMm)));
  return {
    ...last,
    noseWidthMm: round1(median(samples.map((s) => s.noseWidthMm))),
    noseBridgeToChinDipMm: round1(median(samples.map((s) => s.noseBridgeToChinDipMm))),
    noseBridgeToSubnasaleMm: round1(median(samples.map((s) => s.noseBridgeToSubnasaleMm))),
    noseUnderLengthMm: round1(median(samples.map((s) => s.noseUnderLengthMm))),
    noseProjectionMm: proj,
    nasalBridgeHeightMm: bridgeH,
    noseBridgeWidthMm: round1(median(samples.map((s) => s.noseBridgeWidthMm))),
    mouthWidthMm: round1(median(samples.map((s) => s.mouthWidthMm))),
    subnasaleToChinDipMm: round1(median(samples.map((s) => s.subnasaleToChinDipMm))),
    faceWidthMm: round1(median(samples.map((s) => s.faceWidthMm))),
    faceHeightMm: round1(median(samples.map((s) => s.faceHeightMm))),
    interpupillaryDistanceMm: round1(median(samples.map((s) => s.interpupillaryDistanceMm))),
    intercanthalWidthMm: round1(median(samples.map((s) => s.intercanthalWidthMm))),
    jawWidthMm: round1(median(samples.map((s) => s.jawWidthMm))),
    templeWidthMm: round1(median(samples.map((s) => s.templeWidthMm))),
    facialSymmetryScore: round1(median(samples.map((s) => s.facialSymmetryScore))),
    nasalBridgeProfile: classifyNasalBridge(bridgeH),
    noseProjectionProfile: classifyNoseProjection(proj),
    samplesAveraged: samples.length,
    confidenceScore: Math.min(0.96, last.confidenceScore + 0.05),
    timestampMs: Date.now(),
  };
}
