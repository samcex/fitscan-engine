import { FaceMeasurements } from "./types.js";

const clamp = (v: number, min: number, max: number) =>
  Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : min;

// --- Eyewear Sizing ---

export type EyewearWidthCategory = "NARROW" | "MEDIUM" | "WIDE" | "EXTRA_WIDE";
export type EyewearBridgeFit = "LOW_BRIDGE" | "STANDARD_BRIDGE" | "HIGH_BRIDGE";

export interface EyewearFitRecommendation {
  frameWidthCategory: EyewearWidthCategory;
  bridgeFit: EyewearBridgeFit;
  recommendedLensMm: number;
  recommendedBridgeMm: number;
  recommendedTempleMm: number;
  /** Standard optical frame sizing code (lens-bridge-temple), e.g. "52-18-145". */
  specCode: string;
  ipdMm: number;
}

export function recommendEyewearFit(m: FaceMeasurements): EyewearFitRecommendation {
  const widthRef =
    Number.isFinite(m.templeWidthMm) && m.templeWidthMm > 0
      ? m.faceWidthMm * 0.65 + m.templeWidthMm * 0.35
      : m.faceWidthMm;

  let frameWidthCategory: EyewearWidthCategory;
  if (widthRef < 128) {
    frameWidthCategory = "NARROW";
  } else if (widthRef <= 140) {
    frameWidthCategory = "MEDIUM";
  } else if (widthRef <= 150) {
    frameWidthCategory = "WIDE";
  } else {
    frameWidthCategory = "EXTRA_WIDE";
  }

  const bridgeFit: EyewearBridgeFit =
    m.nasalBridgeProfile === "LOW"
      ? "LOW_BRIDGE"
      : m.nasalBridgeProfile === "HIGH"
        ? "HIGH_BRIDGE"
        : "STANDARD_BRIDGE";

  const recommendedBridgeMm = Math.round(clamp(m.noseBridgeWidthMm, 15, 22));
  const recommendedLensMm = Math.round(
    clamp((widthRef - recommendedBridgeMm - 18) / 2, 46, 60)
  );

  let recommendedTempleMm: number;
  if (widthRef < 128 && m.faceHeightMm < 178) {
    recommendedTempleMm = 135;
  } else if (widthRef <= 138) {
    recommendedTempleMm = 140;
  } else if (widthRef <= 149) {
    recommendedTempleMm = 145;
  } else {
    recommendedTempleMm = 150;
  }

  return {
    frameWidthCategory,
    bridgeFit,
    recommendedLensMm,
    recommendedBridgeMm,
    recommendedTempleMm,
    specCode: `${recommendedLensMm}-${recommendedBridgeMm}-${recommendedTempleMm}`,
    ipdMm: m.interpupillaryDistanceMm,
  };
}

// --- Ski / Snow Goggle Sizing ---

export type GoggleSize = "SMALL" | "MEDIUM" | "LARGE";

export interface SkiGoggleFitRecommendation {
  size: GoggleSize;
  lowBridgeFitRecommended: boolean;
  rationale: string;
}

export function recommendSkiGoggleFit(m: FaceMeasurements): SkiGoggleFitRecommendation {
  const lowBridgeFitRecommended =
    m.nasalBridgeProfile === "LOW" || m.nasalBridgeHeightMm < 8.5;

  let size: GoggleSize;
  if (m.faceWidthMm < 130 && m.faceHeightMm < 185) {
    size = "SMALL";
  } else if (m.faceWidthMm > 145 || m.faceHeightMm > 205) {
    size = "LARGE";
  } else {
    size = "MEDIUM";
  }

  const bridgeNote = lowBridgeFitRecommended
    ? "Low-bridge (Asian Fit) foam contour is recommended to eliminate nose-bridge gaps and fogging."
    : "Standard nasal bridge foam contour should seal cleanly along the nose bridge.";

  const rationale = `Recommended ${size} chassis for ${m.faceWidthMm.toFixed(1)} mm bizygomatic width and ${m.faceHeightMm.toFixed(1)} mm face height. ${bridgeNote}`;

  return {
    size,
    lowBridgeFitRecommended,
    rationale,
  };
}

// --- Respirator Sizing (NIOSH / EN-140 style bivariate panel) ---

export type RespiratorSize = "SMALL" | "MEDIUM" | "LARGE";

export interface RespiratorFitRecommendation {
  size: RespiratorSize;
  sealRiskNotes: string[];
}

export function recommendRespiratorFit(m: FaceMeasurements): RespiratorFitRecommendation {
  let size: RespiratorSize;
  if (m.noseBridgeToChinDipMm < 92 && m.faceWidthMm < 134) {
    size = "SMALL";
  } else if (m.noseBridgeToChinDipMm > 106 || m.faceWidthMm > 146) {
    size = "LARGE";
  } else {
    size = "MEDIUM";
  }

  const sealRiskNotes: string[] = [];

  if (m.nasalBridgeProfile === "LOW") {
    sealRiskNotes.push(
      "Low nasal bridge detected: prioritize respirators with a moldable nose clip or thick foam nose cushion to prevent upper-bridge air leakage."
    );
  } else if (m.nasalBridgeProfile === "HIGH") {
    sealRiskNotes.push(
      "High nasal bridge detected: ensure the nosepiece has adequate vertical clearance to avoid bridge pressure points and cheek-side gapping."
    );
  }

  if (m.noseProjectionProfile === "PROMINENT") {
    sealRiskNotes.push(
      "Prominent nose projection: choose a deep-cup or duckbill/3-panel geometry to prevent tip contact."
    );
  }

  if (m.chinProfile === "RECESSED") {
    sealRiskNotes.push(
      "Recessed chin profile: verify lower-chin skirt seal during quantitative/qualitative fit testing."
    );
  }

  if (m.faceWidthMm < 124) {
    sealRiskNotes.push(
      "Narrow bizygomatic width: inspect lateral cheek perimeter for potential inward leakage."
    );
  } else if (m.faceWidthMm > 152) {
    sealRiskNotes.push(
      "Wide bizygomatic width: ensure strap tension distributes evenly without pinching cheek edges."
    );
  }

  if (sealRiskNotes.length === 0) {
    sealRiskNotes.push(
      "Balanced facial geometry within standard NIOSH/EN-140 seal envelope; confirm with a standard user seal check."
    );
  }

  return { size, sealRiskNotes };
}

// --- VR / MR Headset Sizing ---

export type VrIpdBracket = "NARROW" | "STANDARD" | "WIDE";
export type VrLightLeakRisk = "LOW" | "MODERATE" | "HIGH";

export interface VrHeadsetFitRecommendation {
  ipdMm: number;
  ipdSettingBracket: VrIpdBracket;
  lightLeakRisk: VrLightLeakRisk;
  recommendedFacialInterface: string;
}

export function recommendVrHeadsetFit(m: FaceMeasurements): VrHeadsetFitRecommendation {
  const ipdMm = m.interpupillaryDistanceMm;

  let ipdSettingBracket: VrIpdBracket;
  if (ipdMm < 60) {
    ipdSettingBracket = "NARROW";
  } else if (ipdMm <= 66) {
    ipdSettingBracket = "STANDARD";
  } else {
    ipdSettingBracket = "WIDE";
  }

  let lightLeakRisk: VrLightLeakRisk;
  if (m.nasalBridgeProfile === "LOW") {
    lightLeakRisk = "HIGH";
  } else if (m.nasalBridgeProfile === "MEDIUM") {
    lightLeakRisk = "MODERATE";
  } else {
    lightLeakRisk = "LOW";
  }

  let recommendedFacialInterface: string;
  if (m.nasalBridgeProfile === "LOW") {
    recommendedFacialInterface =
      m.faceWidthMm > 144
        ? "Wide Low-Bridge Cushion with Silicone Nose Light Blocker"
        : "Low-Bridge Cushion with Silicone Nose Light Blocker";
  } else if (m.faceWidthMm < 128) {
    recommendedFacialInterface = "Narrow / Deep-Contoured Facial Interface";
  } else if (m.faceWidthMm > 146) {
    recommendedFacialInterface = "Wide-Contour Facial Interface";
  } else {
    recommendedFacialInterface = "Standard Facial Interface";
  }

  return {
    ipdMm,
    ipdSettingBracket,
    lightLeakRisk,
    recommendedFacialInterface,
  };
}
