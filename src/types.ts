export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export type CalibrationMethod = "IRIS_AUTO" | "CARD_CALIBRATED" | "MANUAL_ADJUSTED";
export type NasalBridgeProfile = "LOW" | "MEDIUM" | "HIGH";
export type NoseProjectionProfile = "COMPACT" | "STANDARD" | "PROMINENT";
export type ChinProfile = "RECESSED" | "BALANCED" | "PROMINENT";

export interface HeadPose {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  isFrontAligned: boolean;
  isSideProfileAligned: boolean;
}

export interface CalibrationAnchor {
  method: CalibrationMethod;
  personalIrisDiameterMm: number;
  personalIpdMm: number | null;
  cardWidthPx: number | null;
  mmPerPxAtCalibration: number | null;
}

export const DEFAULT_CALIBRATION_ANCHOR: CalibrationAnchor = {
  method: "IRIS_AUTO",
  personalIrisDiameterMm: 11.7,
  personalIpdMm: null,
  cardWidthPx: null,
  mmPerPxAtCalibration: null,
};

/**
 * Millimeter-calibrated 3D facial anthropometry measurements derived purely on-device.
 * Suitable for eyewear, ski goggles, respirators, VR/MR headsets, and medical masks.
 */
export interface FaceMeasurements {
  noseWidthMm: number;
  noseBridgeToChinDipMm: number;
  noseBridgeToSubnasaleMm: number;
  noseUnderLengthMm: number;
  noseProjectionMm: number;
  nasalBridgeHeightMm: number;
  noseBridgeWidthMm: number;
  mouthWidthMm: number;
  subnasaleToChinDipMm: number;
  faceWidthMm: number;
  faceHeightMm: number;
  interpupillaryDistanceMm: number;
  /** Inner eye corner (endocanthion-to-endocanthion) span in millimeters. */
  intercanthalWidthMm: number;
  /** Bigonial jaw width in millimeters. */
  jawWidthMm: number;
  /** Temporal (temple-to-temple) width in millimeters. */
  templeWidthMm: number;
  /** 0–100 bilateral facial symmetry index comparing left/right landmarks to the facial midline. */
  facialSymmetryScore: number;
  nasalBridgeProfile: NasalBridgeProfile;
  noseProjectionProfile: NoseProjectionProfile;
  chinProfile: ChinProfile;
  hasSideProfileScan: boolean;
  calibrationMethod: CalibrationMethod;
  confidenceScore: number;
  samplesAveraged: number;
  timestampMs: number;
}

export interface LiveFaceAnalysis {
  landmarks: Point3D[];
  frameWidth: number;
  frameHeight: number;
  headPose: HeadPose;
  faceWidthRatio: number;
  irisDiameterPx: number;
  ipdPx: number;
  mmPerPx: number;
  measurements: FaceMeasurements;
  guidanceMessage: string;
  isDistanceGood: boolean;
  isCentered: boolean;
  isReadyForFrontCapture: boolean;
  isReadyForSideCapture: boolean;
}

export interface SideProfileSample {
  nasalBridgeHeightMm: number;
  noseProjectionMm: number;
  noseUnderLengthMm: number;
  chinOffsetMm: number;
  yawMagnitudeDeg: number;
}

export type OverlayTopAnchor =
  | "CROWN_ABOVE_FOREHEAD"
  | "GLABELLA"
  | "NASION_BRIDGE"
  | "NOSE_TIP"
  | "ALARE_LINE";

export type OverlayBottomAnchor =
  | "CHIN_PROMINENCE"
  | "CHIN_DIP"
  | "UPPER_LIP"
  | "SUBNASALE"
  | "CHEEKBONE_LINE";

/**
 * Declarative 3D anchor specification for warping any transparent PNG/WebP product asset
 * (eyeglasses, ski goggles, respirators, VR headsets, medical masks) onto live face landmarks.
 */
export interface OverlayPlacementSpec {
  /** Multiplier relative to bizygomatic face width (e.g. 0.95 for eyeglasses, 1.10 for goggles). */
  widthFactorOfFace: number;
  topAnchor: OverlayTopAnchor;
  bottomAnchor: OverlayBottomAnchor;
  /** Vertical offset from topAnchor as a fraction of faceWidthPx (negative = upward). */
  topOffsetFaceFrac: number;
  /** Vertical offset from bottomAnchor as a fraction of faceWidthPx (positive = downward). */
  bottomOffsetFaceFrac: number;
  /** Forward 3D protrusion parallax strength along the nose centerline (0.05 – 0.25). */
  centerProtrusionFrac: number;
  /** Set true for top-of-head arch straps/frames that soften upper protrusion. */
  isTopArch?: boolean;
}

export interface OverlayAssetSpec {
  id: string;
  imageUrl: string;
  placement: OverlayPlacementSpec;
}
