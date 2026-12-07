import { describe, expect, it } from "vitest";
import {
  recommendEyewearFit,
  recommendRespiratorFit,
  recommendSkiGoggleFit,
  recommendVrHeadsetFit,
} from "./sizingPresets.js";
import { FaceMeasurements } from "./types.js";

function makeMeasurements(overrides?: Partial<FaceMeasurements>): FaceMeasurements {
  return {
    noseWidthMm: 38,
    noseBridgeToChinDipMm: 96,
    noseBridgeToSubnasaleMm: 52,
    noseUnderLengthMm: 20,
    noseProjectionMm: 22,
    nasalBridgeHeightMm: 10.5,
    noseBridgeWidthMm: 18,
    mouthWidthMm: 52,
    subnasaleToChinDipMm: 42,
    faceWidthMm: 136,
    faceHeightMm: 190,
    interpupillaryDistanceMm: 63,
    intercanthalWidthMm: 34,
    jawWidthMm: 110,
    templeWidthMm: 134,
    facialSymmetryScore: 97,
    nasalBridgeProfile: "MEDIUM",
    noseProjectionProfile: "STANDARD",
    chinProfile: "BALANCED",
    hasSideProfileScan: true,
    calibrationMethod: "IRIS_AUTO",
    confidenceScore: 0.9,
    samplesAveraged: 8,
    timestampMs: Date.now(),
    ...overrides,
  };
}

describe("Sizing Presets", () => {
  describe("recommendEyewearFit", () => {
    it("categorizes narrow, medium, wide, and extra-wide faces with valid L-B-T specCode", () => {
      const specRegex = /^\d{2}-\d{2}-\d{3}$/;

      const narrow = recommendEyewearFit(
        makeMeasurements({ faceWidthMm: 120, templeWidthMm: 118, faceHeightMm: 170, noseBridgeWidthMm: 16 })
      );
      expect(narrow.frameWidthCategory).toBe("NARROW");
      expect(narrow.recommendedTempleMm).toBe(135);
      expect(narrow.specCode).toMatch(specRegex);

      const medium = recommendEyewearFit(
        makeMeasurements({ faceWidthMm: 136, templeWidthMm: 134, noseBridgeWidthMm: 18 })
      );
      expect(medium.frameWidthCategory).toBe("MEDIUM");
      expect(medium.recommendedTempleMm).toBe(140);
      expect(medium.specCode).toMatch(specRegex);

      const wide = recommendEyewearFit(
        makeMeasurements({ faceWidthMm: 146, templeWidthMm: 144, noseBridgeWidthMm: 20 })
      );
      expect(wide.frameWidthCategory).toBe("WIDE");
      expect(wide.recommendedTempleMm).toBe(145);
      expect(wide.specCode).toMatch(specRegex);

      const extraWide = recommendEyewearFit(
        makeMeasurements({ faceWidthMm: 158, templeWidthMm: 156, noseBridgeWidthMm: 24 })
      );
      expect(extraWide.frameWidthCategory).toBe("EXTRA_WIDE");
      expect(extraWide.recommendedTempleMm).toBe(150);
      expect(extraWide.recommendedBridgeMm).toBe(22); // clamped max
      expect(extraWide.specCode).toMatch(specRegex);
    });

    it("maps low, medium, and high nasal bridge profiles and handles missing templeWidthMm", () => {
      expect(recommendEyewearFit(makeMeasurements({ nasalBridgeProfile: "LOW" })).bridgeFit).toBe("LOW_BRIDGE");
      expect(recommendEyewearFit(makeMeasurements({ nasalBridgeProfile: "MEDIUM" })).bridgeFit).toBe("STANDARD_BRIDGE");
      expect(recommendEyewearFit(makeMeasurements({ nasalBridgeProfile: "HIGH" })).bridgeFit).toBe("HIGH_BRIDGE");

      const fallback = recommendEyewearFit(makeMeasurements({ faceWidthMm: 135, templeWidthMm: 0 }));
      expect(fallback.frameWidthCategory).toBe("MEDIUM");
      expect(fallback.specCode).toMatch(/^\d{2}-\d{2}-\d{3}$/);
    });
  });

  describe("recommendSkiGoggleFit", () => {
    it("recommends Small, Medium, and Large chassis and flags low-bridge fit", () => {
      const smallLow = recommendSkiGoggleFit(
        makeMeasurements({
          faceWidthMm: 124,
          faceHeightMm: 175,
          nasalBridgeProfile: "LOW",
          nasalBridgeHeightMm: 6.5,
        })
      );
      expect(smallLow.size).toBe("SMALL");
      expect(smallLow.lowBridgeFitRecommended).toBe(true);
      expect(smallLow.rationale).toContain("Low-bridge");

      const mediumStd = recommendSkiGoggleFit(
        makeMeasurements({
          faceWidthMm: 138,
          faceHeightMm: 192,
          nasalBridgeProfile: "MEDIUM",
          nasalBridgeHeightMm: 10.5,
        })
      );
      expect(mediumStd.size).toBe("MEDIUM");
      expect(mediumStd.lowBridgeFitRecommended).toBe(false);

      const largeBorderlineLow = recommendSkiGoggleFit(
        makeMeasurements({
          faceWidthMm: 150,
          faceHeightMm: 210,
          nasalBridgeProfile: "MEDIUM",
          nasalBridgeHeightMm: 8.2, // < 8.5 triggers low-bridge recommendation
        })
      );
      expect(largeBorderlineLow.size).toBe("LARGE");
      expect(largeBorderlineLow.lowBridgeFitRecommended).toBe(true);
    });
  });

  describe("recommendRespiratorFit", () => {
    it("recommends Small, Medium, and Large sizes with targeted seal-risk notes", () => {
      const smallLow = recommendRespiratorFit(
        makeMeasurements({
          noseBridgeToChinDipMm: 88,
          faceWidthMm: 122,
          nasalBridgeProfile: "LOW",
          chinProfile: "RECESSED",
        })
      );
      expect(smallLow.size).toBe("SMALL");
      expect(smallLow.sealRiskNotes.some((n) => n.toLowerCase().includes("low nasal bridge"))).toBe(true);
      expect(smallLow.sealRiskNotes.some((n) => n.toLowerCase().includes("recessed chin"))).toBe(true);
      expect(smallLow.sealRiskNotes.some((n) => n.toLowerCase().includes("narrow"))).toBe(true);

      const largeHigh = recommendRespiratorFit(
        makeMeasurements({
          noseBridgeToChinDipMm: 112,
          faceWidthMm: 155,
          nasalBridgeProfile: "HIGH",
          noseProjectionProfile: "PROMINENT",
        })
      );
      expect(largeHigh.size).toBe("LARGE");
      expect(largeHigh.sealRiskNotes.some((n) => n.toLowerCase().includes("high nasal bridge"))).toBe(true);
      expect(largeHigh.sealRiskNotes.some((n) => n.toLowerCase().includes("prominent nose"))).toBe(true);
      expect(largeHigh.sealRiskNotes.some((n) => n.toLowerCase().includes("wide"))).toBe(true);

      const balanced = recommendRespiratorFit(makeMeasurements());
      expect(balanced.size).toBe("MEDIUM");
      expect(balanced.sealRiskNotes.length).toBe(1);
      expect(balanced.sealRiskNotes[0]).toContain("Balanced facial geometry");
    });
  });

  describe("recommendVrHeadsetFit", () => {
    it("categorizes Narrow/Standard/Wide IPD brackets and High light-leak risk on low bridge", () => {
      const narrowLow = recommendVrHeadsetFit(
        makeMeasurements({
          interpupillaryDistanceMm: 57.5,
          nasalBridgeProfile: "LOW",
          faceWidthMm: 132,
        })
      );
      expect(narrowLow.ipdSettingBracket).toBe("NARROW");
      expect(narrowLow.lightLeakRisk).toBe("HIGH");
      expect(narrowLow.recommendedFacialInterface).toContain("Low-Bridge");

      const stdMed = recommendVrHeadsetFit(
        makeMeasurements({
          interpupillaryDistanceMm: 63.0,
          nasalBridgeProfile: "MEDIUM",
          faceWidthMm: 138,
        })
      );
      expect(stdMed.ipdSettingBracket).toBe("STANDARD");
      expect(stdMed.lightLeakRisk).toBe("MODERATE");
      expect(stdMed.recommendedFacialInterface).toBe("Standard Facial Interface");

      const wideHigh = recommendVrHeadsetFit(
        makeMeasurements({
          interpupillaryDistanceMm: 69.5,
          nasalBridgeProfile: "HIGH",
          faceWidthMm: 150,
        })
      );
      expect(wideHigh.ipdSettingBracket).toBe("WIDE");
      expect(wideHigh.lightLeakRisk).toBe("LOW");
      expect(wideHigh.recommendedFacialInterface).toContain("Wide");
    });
  });
});
