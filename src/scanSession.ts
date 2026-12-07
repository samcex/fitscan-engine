import {
  aggregateFrontalSamples,
  extractSideProfileSample,
  median,
  mergeWithSideProfile,
} from "./faceGeometryEngine.js";
import { FaceMeasurements, LiveFaceAnalysis, SideProfileSample } from "./types.js";

export type ScanStage = "IDLE" | "FRONT_CAPTURE" | "SIDE_PROFILE_CAPTURE" | "COMPLETE";

export interface ScanSessionOptions {
  /** Number of aligned frontal frames to buffer before locking frontal measurements. Default: 8 */
  frontTargetFrames?: number;
  /** Number of side-profile frames to buffer before merging depth metrics. Default: 6 */
  sideTargetFrames?: number;
  /** Minimum measurement confidence required to accept a frontal frame. Default: 0.7 */
  minFrontConfidence?: number;
  /** Whether to transition to side-profile capture after frontal lock. Default: true */
  enableSideProfile?: boolean;
}

export interface ScanSessionSnapshot {
  stage: ScanStage;
  /** Normalized 0..1 progress through frontal capture. */
  frontProgress: number;
  /** Normalized 0..1 progress through side-profile capture. */
  sideProgress: number;
  lockedFrontalMmPerPx: number | null;
  frontalMeasurements: FaceMeasurements | null;
  finalMeasurements: FaceMeasurements | null;
  guidance: string;
}

/**
 * Framework-agnostic guided 3D face-scan state machine.
 * Coordinates frontal multi-frame median locking, graceful wobble decay,
 * optional side-profile depth capture, and manual capture/skip overrides.
 */
export class ScanSession {
  private readonly frontTargetFrames: number;
  private readonly sideTargetFrames: number;
  private readonly minFrontConfidence: number;
  private readonly enableSideProfile: boolean;

  private stage: ScanStage = "IDLE";
  private frontSamples: FaceMeasurements[] = [];
  private frontScales: number[] = [];
  private sideSamples: SideProfileSample[] = [];
  private lockedFrontalMmPerPx: number | null = null;
  private frontalMeasurements: FaceMeasurements | null = null;
  private finalMeasurements: FaceMeasurements | null = null;
  private lastGuidance = "Position your face in the frame to begin";

  constructor(options: ScanSessionOptions = {}) {
    this.frontTargetFrames =
      options.frontTargetFrames !== undefined && Number.isFinite(options.frontTargetFrames)
        ? Math.max(1, Math.floor(options.frontTargetFrames))
        : 8;
    this.sideTargetFrames =
      options.sideTargetFrames !== undefined && Number.isFinite(options.sideTargetFrames)
        ? Math.max(1, Math.floor(options.sideTargetFrames))
        : 6;
    this.minFrontConfidence =
      options.minFrontConfidence !== undefined && Number.isFinite(options.minFrontConfidence)
        ? Math.max(0, Math.min(1, options.minFrontConfidence))
        : 0.7;
    this.enableSideProfile = options.enableSideProfile ?? true;
  }

  /** Transitions from IDLE to FRONT_CAPTURE. */
  start(): ScanSessionSnapshot {
    if (this.stage === "IDLE") {
      this.stage = "FRONT_CAPTURE";
      this.lastGuidance = "Look straight ahead and hold still";
    }
    return this.getSnapshot();
  }

  /**
   * Feeds a live analyzed frame into the scan state machine.
   * Automatically starts from IDLE on the first frame.
   */
  pushFrame(analysis: LiveFaceAnalysis): ScanSessionSnapshot {
    if (this.stage === "COMPLETE") {
      return this.getSnapshot();
    }

    if (this.stage === "IDLE") {
      this.stage = "FRONT_CAPTURE";
    }

    if (this.stage === "FRONT_CAPTURE") {
      const validFront =
        analysis.isReadyForFrontCapture &&
        analysis.measurements.confidenceScore >= this.minFrontConfidence &&
        Number.isFinite(analysis.mmPerPx) &&
        analysis.mmPerPx > 0;

      if (validFront) {
        this.frontSamples.push(analysis.measurements);
        this.frontScales.push(analysis.mmPerPx);
        this.lastGuidance = "Hold still — capturing frontal geometry...";

        if (this.frontSamples.length >= this.frontTargetFrames) {
          this.lockFrontalCapture();
        }
      } else {
        // Graceful -1 decay on brief wobble instead of harsh reset
        if (this.frontSamples.length > 0) {
          this.frontSamples.pop();
          this.frontScales.pop();
        }
        this.lastGuidance = analysis.guidanceMessage || "Align your face straight ahead";
      }

      return this.getSnapshot();
    }

    if (this.stage === "SIDE_PROFILE_CAPTURE") {
      if (analysis.isReadyForSideCapture) {
        const sample = extractSideProfileSample(analysis, this.lockedFrontalMmPerPx);
        this.sideSamples.push(sample);
        this.lastGuidance = "Great — hold side profile briefly...";

        if (this.sideSamples.length >= this.sideTargetFrames && this.frontalMeasurements) {
          this.finalMeasurements = mergeWithSideProfile(
            this.frontalMeasurements,
            this.sideSamples
          );
          this.stage = "COMPLETE";
          this.lastGuidance = "3D scan complete";
        }
      } else {
        this.lastGuidance = "Slowly turn your head 45° to the left or right";
      }
    }

    return this.getSnapshot();
  }

  /**
   * Immediately captures the current frame for the active stage without waiting
   * for the full auto-capture buffer.
   */
  captureManual(analysis: LiveFaceAnalysis): ScanSessionSnapshot {
    if (this.stage === "COMPLETE") {
      return this.getSnapshot();
    }

    if (this.stage === "IDLE" || this.stage === "FRONT_CAPTURE") {
      this.frontSamples.push(analysis.measurements);
      if (Number.isFinite(analysis.mmPerPx) && analysis.mmPerPx > 0) {
        this.frontScales.push(analysis.mmPerPx);
      }
      this.lockFrontalCapture();
      return this.getSnapshot();
    }

    if (this.stage === "SIDE_PROFILE_CAPTURE" && this.frontalMeasurements) {
      const sample = extractSideProfileSample(analysis, this.lockedFrontalMmPerPx);
      this.sideSamples.push(sample);
      this.finalMeasurements = mergeWithSideProfile(this.frontalMeasurements, this.sideSamples);
      this.stage = "COMPLETE";
      this.lastGuidance = "3D scan complete";
    }

    return this.getSnapshot();
  }

  /**
   * Skips side-profile capture and completes the session using the locked frontal measurements.
   */
  skipSideProfile(): ScanSessionSnapshot {
    if (this.stage === "SIDE_PROFILE_CAPTURE" && this.frontalMeasurements) {
      this.finalMeasurements = this.frontalMeasurements;
      this.stage = "COMPLETE";
      this.lastGuidance = "Frontal scan complete";
    }
    return this.getSnapshot();
  }

  /** Resets the session back to IDLE and clears all captured buffers. */
  reset(): ScanSessionSnapshot {
    this.stage = "IDLE";
    this.frontSamples = [];
    this.frontScales = [];
    this.sideSamples = [];
    this.lockedFrontalMmPerPx = null;
    this.frontalMeasurements = null;
    this.finalMeasurements = null;
    this.lastGuidance = "Position your face in the frame to begin";
    return this.getSnapshot();
  }

  getSnapshot(): ScanSessionSnapshot {
    const frontProgress =
      this.stage === "SIDE_PROFILE_CAPTURE" || this.stage === "COMPLETE"
        ? 1
        : Math.min(1, this.frontSamples.length / this.frontTargetFrames);
    const sideProgress =
      this.stage === "COMPLETE" && this.finalMeasurements?.hasSideProfileScan
        ? 1
        : Math.min(1, this.sideSamples.length / this.sideTargetFrames);

    return {
      stage: this.stage,
      frontProgress,
      sideProgress,
      lockedFrontalMmPerPx: this.lockedFrontalMmPerPx,
      frontalMeasurements: this.frontalMeasurements,
      finalMeasurements: this.finalMeasurements,
      guidance: this.lastGuidance,
    };
  }

  private lockFrontalCapture(): void {
    this.frontalMeasurements = aggregateFrontalSamples(this.frontSamples);
    this.lockedFrontalMmPerPx = this.frontScales.length > 0 ? median(this.frontScales) : null;

    if (this.enableSideProfile) {
      this.stage = "SIDE_PROFILE_CAPTURE";
      this.lastGuidance = "Frontal locked — slowly turn head 45° for side profile";
    } else {
      this.finalMeasurements = this.frontalMeasurements;
      this.stage = "COMPLETE";
      this.lastGuidance = "Frontal scan complete";
    }
  }
}
