import { LM } from "./landmarks.js";
import { dist3DPx } from "./faceGeometryEngine.js";
import type { LiveFaceAnalysis, Point3D } from "./types.js";

/** Upper/lower pre-auricular MediaPipe contour indices (part of FACE_OVAL_CONTOUR). */
const UPPER_PRE_AURICULAR_LEFT = 162;
const UPPER_PRE_AURICULAR_RIGHT = 389;
const LOWER_PRE_AURICULAR_LEFT = 93;
const LOWER_PRE_AURICULAR_RIGHT = 323;

export interface EarAnchor3D {
  /** Superior auricular helix crest where eyeglass/sunglass temple arms hook over the ear. */
  topHelix: Point3D;
  /** Tragus / external auditory meatus anchor. */
  tragus: Point3D;
  /** Inferior earlobe anchor. */
  lobe: Point3D;
  /** 0–1 visibility of this ear given head yaw (near-camera high, occluded far-camera low). */
  visibility: number;
  /** 0–1 estimation confidence combining scale/pose quality, visibility, and hair occlusion. */
  confidence: number;
}

export interface EarGeometryResult {
  leftEar: EarAnchor3D;
  rightEar: EarAnchor3D;
  /** Visibility-weighted hinge-to-ear-tip temple arm length in millimeters (122–162 mm). */
  templeArmLengthMm: number;
  /** Left side estimated temple arm length in millimeters (122–162 mm). */
  leftTempleArmMm: number;
  /** Right side estimated temple arm length in millimeters (122–162 mm). */
  rightTempleArmMm: number;
  /**
   * Vertical offset of the ear top-helix relative to the outer-canthus eye line in millimeters.
   * Positive = ears sit above the eye line (increases pantoscopic tilt); negative = below.
   */
  earHeightOffsetMm: number;
  /** Standard optical temple arm specification snapped from templeArmLengthMm. */
  recommendedTempleSpecMm: 135 | 140 | 145 | 150;
  /** 3-point 3D AR sunglass temple arm path: [outerFrameHinge, midTemple, earHelixHook]. */
  sunglassTemplePathLeft: [Point3D, Point3D, Point3D];
  /** 3-point 3D AR sunglass temple arm path: [outerFrameHinge, midTemple, earHelixHook]. */
  sunglassTemplePathRight: [Point3D, Point3D, Point3D];
}

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

const clamp = (v: number, min: number, max: number): number => {
  if (!Number.isFinite(v)) return min;
  return Math.max(min, Math.min(max, v));
};

const round1 = (v: number): number => (Number.isFinite(v) ? Math.round(v * 10) / 10 : 0);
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

function toPxVec(p: Point3D, w: number, h: number): Vec3 {
  return { x: p.x * w, y: p.y * h, z: p.z * w };
}

function fromPxVec(v: Vec3, w: number, h: number): Point3D {
  return {
    x: v.x / w,
    y: v.y / h,
    z: v.z / w,
  };
}

function addScaled(base: Vec3, dir: Vec3, scale: number): Vec3 {
  return {
    x: base.x + dir.x * scale,
    y: base.y + dir.y * scale,
    z: base.z + dir.z * scale,
  };
}

function subVec(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dotVec(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/**
 * Builds an orthonormal 3D head-frame basis (right, down, back) in pixel space
 * from Euler head pose angles (yawDeg, pitchDeg, rollDeg).
 */
function buildHeadBasis(yawDeg: number, pitchDeg: number, rollDeg: number): {
  right: Vec3;
  down: Vec3;
  back: Vec3;
} {
  const yaw = (clamp(yawDeg, -85, 85) * Math.PI) / 180;
  const pitch = (clamp(pitchDeg, -45, 45) * Math.PI) / 180;
  const roll = (clamp(rollDeg, -60, 60) * Math.PI) / 180;

  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);

  const rotate = (v: Vec3): Vec3 => {
    // Pitch around X (positive pitch = chin up => back vector tilts +Y)
    const x1 = v.x;
    const y1 = v.y * cp + v.z * sp;
    const z1 = -v.y * sp + v.z * cp;

    // Yaw around Y (positive yaw = nose turns +X => back vector tilts -X)
    const x2 = x1 * cy - z1 * sy;
    const y2 = y1;
    const z2 = x1 * sy + z1 * cy;

    // Roll around Z (positive roll = clockwise in image coordinates)
    const x3 = x2 * cr - y2 * sr;
    const y3 = x2 * sr + y2 * cr;
    const z3 = z2;

    return { x: x3, y: y3, z: z3 };
  };

  return {
    right: rotate({ x: 1, y: 0, z: 0 }),
    down: rotate({ x: 0, y: 1, z: 0 }),
    back: rotate({ x: 0, y: 0, z: 1 }),
  };
}

/**
 * Computes ear visibility (0..1) from signed facing yaw.
 * facingYaw > 0: ear is turned toward the camera (near-camera ear, 0.85–1.0).
 * facingYaw < 0: ear is turned away from the camera; drops smoothly past 35° occlusion.
 */
function computeEarVisibility(facingYawDeg: number): number {
  if (facingYawDeg >= 0) {
    const boost = (Math.min(facingYawDeg, 45) / 45) * 0.12;
    return round3(clamp(0.88 + boost, 0.85, 1.0));
  }
  const awayDeg = -facingYawDeg;
  if (awayDeg <= 35) {
    return round3(clamp(0.88 - (awayDeg / 35) * 0.30, 0.55, 0.88));
  }
  const occluded = 0.58 * Math.exp(-(awayDeg - 35) / 16);
  return round3(clamp(occluded, 0.05, 0.58));
}

/**
 * Snaps continuous temple arm length in millimeters to standard optical temple specs.
 */
function snapTempleSpecMm(templeArmLengthMm: number): 135 | 140 | 145 | 150 {
  if (templeArmLengthMm < 137.5) return 135;
  if (templeArmLengthMm < 142.5) return 140;
  if (templeArmLengthMm < 147.5) return 145;
  return 150;
}

/**
 * Estimates 3D left/right ear anchor points (topHelix, tragus, lobe), optical temple arm lengths,
 * vertical ear height offset, standard temple specification (135/140/145/150 mm), and 3-point
 * AR sunglass temple-arm paths purely from MediaPipe landmarks, head pose, and mm/px scale.
 */
export function estimateEarGeometry(
  analysis: LiveFaceAnalysis,
  earHairOcclusion?: { left: number; right: number }
): EarGeometryResult {
  const lm = analysis.landmarks;
  const w = Number.isFinite(analysis.frameWidth) && analysis.frameWidth > 0 ? analysis.frameWidth : 1;
  const h = Number.isFinite(analysis.frameHeight) && analysis.frameHeight > 0 ? analysis.frameHeight : 1;
  const mmPerPx = Number.isFinite(analysis.mmPerPx) && analysis.mmPerPx > 0 ? analysis.mmPerPx : 0.25;
  const pxPerMm = 1 / mmPerPx;

  const fallbackZero: Point3D = { x: 0.5, y: 0.5, z: 0 };
  const templeLeft = getLandmarkOrFallback(lm, LM.TEMPLE_LEFT, fallbackZero);
  const templeRight = getLandmarkOrFallback(lm, LM.TEMPLE_RIGHT, fallbackZero);
  const cheekLeft = getLandmarkOrFallback(lm, LM.FACE_LEFT_CHEEK, templeLeft);
  const cheekRight = getLandmarkOrFallback(lm, LM.FACE_RIGHT_CHEEK, templeRight);
  const eyeOuterLeft = getLandmarkOrFallback(lm, LM.LEFT_EYE_OUTER, templeLeft);
  const eyeOuterRight = getLandmarkOrFallback(lm, LM.RIGHT_EYE_OUTER, templeRight);
  const jawLeft = getLandmarkOrFallback(lm, LM.JAW_LEFT, cheekLeft);
  const jawRight = getLandmarkOrFallback(lm, LM.JAW_RIGHT, cheekRight);

  const upperPreLeft = getLandmarkOrFallback(lm, UPPER_PRE_AURICULAR_LEFT, templeLeft);
  const upperPreRight = getLandmarkOrFallback(lm, UPPER_PRE_AURICULAR_RIGHT, templeRight);
  const lowerPreLeft = getLandmarkOrFallback(lm, LOWER_PRE_AURICULAR_LEFT, cheekLeft);
  const lowerPreRight = getLandmarkOrFallback(lm, LOWER_PRE_AURICULAR_RIGHT, cheekRight);

  const faceWidthMm = clamp(
    Number.isFinite(analysis.measurements?.faceWidthMm) && analysis.measurements.faceWidthMm > 0
      ? analysis.measurements.faceWidthMm
      : 140,
    110,
    175
  );
  const faceHeightMm = clamp(
    Number.isFinite(analysis.measurements?.faceHeightMm) && analysis.measurements.faceHeightMm > 0
      ? analysis.measurements.faceHeightMm
      : 185,
    145,
    235
  );
  const baseScaleConfidence = clamp(
    Number.isFinite(analysis.measurements?.confidenceScore)
      ? analysis.measurements.confidenceScore
      : 0.84,
    0.2,
    0.98
  );

  const yawDeg = Number.isFinite(analysis.headPose?.yawDeg) ? analysis.headPose.yawDeg : 0;
  const pitchDeg = Number.isFinite(analysis.headPose?.pitchDeg) ? analysis.headPose.pitchDeg : 0;
  const rollDeg = Number.isFinite(analysis.headPose?.rollDeg) ? analysis.headPose.rollDeg : 0;

  const basis = buildHeadBasis(yawDeg, pitchDeg, rollDeg);

  // Detect mirrored vs unmirrored screen ordering so visibility works in both camera modes
  const leftIsOnScreenLeft = cheekLeft.x <= cheekRight.x;
  const leftScreenSign = leftIsOnScreenLeft ? 1 : -1;

  const leftFacingYaw = yawDeg * leftScreenSign;
  const rightFacingYaw = -yawDeg * leftScreenSign;

  const leftVisibility = computeEarVisibility(leftFacingYaw);
  const rightVisibility = computeEarVisibility(rightFacingYaw);

  const leftOcclusion = clamp(earHairOcclusion?.left ?? 0, 0, 1);
  const rightOcclusion = clamp(earHairOcclusion?.right ?? 0, 0, 1);

  const leftConfidence = round3(
    clamp(baseScaleConfidence * (0.35 + 0.65 * leftVisibility) * (1 - 0.65 * leftOcclusion), 0.05, 0.98)
  );
  const rightConfidence = round3(
    clamp(baseScaleConfidence * (0.35 + 0.65 * rightVisibility) * (1 - 0.65 * rightOcclusion), 0.05, 0.98)
  );

  // Anthropometric offsets scaled to face dimensions
  // Ectocanthus-to-helix depth scales with bizygomatic breadth (ANSUR II ratio ~0.635)
  const targetEyeToHelixDepthMm = clamp(faceWidthMm * 0.635, 72, 108);
  const vertexOffsetMm = 12.0; // Standard sunglass frame anterior vertex distance
  const earDropCurveMm = clamp(faceWidthMm * 0.278, 35, 45); // Behind-ear temple drop-tip length
  const lateralEarOffsetMm = clamp(faceWidthMm * 0.045, 5, 9);
  const hingeLateralOffsetMm = clamp(faceWidthMm * 0.095, 10, 17);
  const tragusDropMm = clamp(faceHeightMm * 0.075, 11, 17);
  const lobeDropMm = clamp(faceHeightMm * 0.165, 24, 36);

  const computeSide = (
    sideSign: -1 | 1, // -1 for screen-left side, +1 for screen-right side
    templePt: Point3D,
    upperPrePt: Point3D,
    cheekPt: Point3D,
    lowerPrePt: Point3D,
    eyeOuterPt: Point3D,
    jawPt: Point3D,
    visibility: number,
    confidence: number
  ): {
    anchor: EarAnchor3D;
    templeArmMm: number;
    earOffsetMm: number;
    path: [Point3D, Point3D, Point3D];
  } => {
    const templeVec = toPxVec(templePt, w, h);
    const upperPreVec = toPxVec(upperPrePt, w, h);
    const cheekVec = toPxVec(cheekPt, w, h);
    const lowerPreVec = toPxVec(lowerPrePt, w, h);
    const eyeOuterVec = toPxVec(eyeOuterPt, w, h);
    const jawVec = toPxVec(jawPt, w, h);

    // Pre-auricular temple anchor blended with upper pre-auricular contour
    const preAuricularTop: Vec3 = {
      x: templeVec.x * 0.7 + upperPreVec.x * 0.3,
      y: templeVec.y * 0.7 + upperPreVec.y * 0.3,
      z: templeVec.z * 0.7 + upperPreVec.z * 0.3,
    };

    // Measured posterior distance from outer eye corner to pre-auricular temple along head back axis
    const measuredEyeToTempleMm = Math.max(
      0,
      dotVec(subVec(preAuricularTop, eyeOuterVec), basis.back) * mmPerPx
    );
    // Remaining posterior projection behind pre-auricular temple to reach the ear helix crest
    const earPosteriorFromTempleMm = clamp(
      targetEyeToHelixDepthMm - measuredEyeToTempleMm,
      18,
      88
    );

    const outwardDir: Vec3 = {
      x: basis.right.x * sideSign,
      y: basis.right.y * sideSign,
      z: basis.right.z * sideSign,
    };

    // 1. Top Helix (superior auricular sulcus where temple arms hook)
    const topHelixVec = addScaled(
      addScaled(preAuricularTop, basis.back, earPosteriorFromTempleMm * pxPerMm),
      outwardDir,
      lateralEarOffsetMm * pxPerMm
    );

    // 2. Tragus (just posterior to cheek/lower pre-auricular junction)
    const tragusBase: Vec3 = {
      x: cheekVec.x * 0.65 + lowerPreVec.x * 0.35,
      y: Math.max(cheekVec.y, preAuricularTop.y + tragusDropMm * pxPerMm),
      z: cheekVec.z * 0.65 + lowerPreVec.z * 0.35,
    };
    const tragusVec = addScaled(
      addScaled(tragusBase, basis.back, earPosteriorFromTempleMm * 0.72 * pxPerMm),
      outwardDir,
      lateralEarOffsetMm * 0.85 * pxPerMm
    );

    // 3. Earlobe (inferior to tragus, aligned between lower pre-auricular and jaw angle)
    const lobeBase: Vec3 = {
      x: lowerPreVec.x * 0.7 + jawVec.x * 0.3,
      y: preAuricularTop.y + lobeDropMm * pxPerMm,
      z: lowerPreVec.z * 0.7 + jawVec.z * 0.3,
    };
    const lobeVec = addScaled(
      addScaled(lobeBase, basis.back, earPosteriorFromTempleMm * 0.68 * pxPerMm),
      outwardDir,
      lateralEarOffsetMm * 0.65 * pxPerMm
    );

    // Sunglass temple arm path: [outerFrameHinge, midTemple, earHelixHook]
    const hingeVec = addScaled(
      addScaled(eyeOuterVec, outwardDir, hingeLateralOffsetMm * pxPerMm),
      basis.back,
      -vertexOffsetMm * pxPerMm
    );
    const midTempleVec = addScaled(
      addScaled(
        {
          x: (hingeVec.x + topHelixVec.x) * 0.5,
          y: (hingeVec.y + topHelixVec.y) * 0.5,
          z: (hingeVec.z + topHelixVec.z) * 0.5,
        },
        outwardDir,
        2.5 * pxPerMm
      ),
      basis.down,
      0
    );

    const topHelix = fromPxVec(topHelixVec, w, h);
    const tragus = fromPxVec(tragusVec, w, h);
    const lobe = fromPxVec(lobeVec, w, h);
    const outerFrameHinge = fromPxVec(hingeVec, w, h);
    const midTemple = fromPxVec(midTempleVec, w, h);

    // Straight hinge-to-ear-helix 3D distance + behind-ear drop curve
    const hingeToHelixMm = dist3DPx(outerFrameHinge, topHelix, w, h) * mmPerPx;
    const templeArmMm = round1(clamp(hingeToHelixMm + earDropCurveMm, 122, 162));

    // Vertical ear height offset relative to outer-canthus eye line (positive = ear above eye line)
    const eyeToHelixDownMm = dotVec(subVec(topHelixVec, eyeOuterVec), basis.down) * mmPerPx;
    const earOffsetMm = clamp(-eyeToHelixDownMm, -25, 25);

    return {
      anchor: {
        topHelix,
        tragus,
        lobe,
        visibility,
        confidence,
      },
      templeArmMm,
      earOffsetMm,
      path: [outerFrameHinge, midTemple, topHelix],
    };
  };

  const leftSideSign: -1 | 1 = leftIsOnScreenLeft ? -1 : 1;
  const rightSideSign: -1 | 1 = leftIsOnScreenLeft ? 1 : -1;

  const leftResult = computeSide(
    leftSideSign,
    templeLeft,
    upperPreLeft,
    cheekLeft,
    lowerPreLeft,
    eyeOuterLeft,
    jawLeft,
    leftVisibility,
    leftConfidence
  );

  const rightResult = computeSide(
    rightSideSign,
    templeRight,
    upperPreRight,
    cheekRight,
    lowerPreRight,
    eyeOuterRight,
    jawRight,
    rightVisibility,
    rightConfidence
  );

  const weightSum = Math.max(leftVisibility + rightVisibility, 1e-4);
  const templeArmLengthMm = round1(
    clamp(
      (leftResult.templeArmMm * leftVisibility + rightResult.templeArmMm * rightVisibility) /
        weightSum,
      122,
      162
    )
  );
  const earHeightOffsetMm = round1(
    clamp(
      (leftResult.earOffsetMm * leftVisibility + rightResult.earOffsetMm * rightVisibility) /
        weightSum,
      -25,
      25
    )
  );

  return {
    leftEar: leftResult.anchor,
    rightEar: rightResult.anchor,
    templeArmLengthMm,
    leftTempleArmMm: leftResult.templeArmMm,
    rightTempleArmMm: rightResult.templeArmMm,
    earHeightOffsetMm,
    recommendedTempleSpecMm: snapTempleSpecMm(templeArmLengthMm),
    sunglassTemplePathLeft: leftResult.path,
    sunglassTemplePathRight: rightResult.path,
  };
}
