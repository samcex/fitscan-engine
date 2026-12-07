import { Point3D } from "./types.js";

export interface Point2D {
  x: number;
  y: number;
}

export interface OneEuroFilterOptions {
  /** Minimum cutoff frequency in Hz (lower = smoother when stationary). Default: 1.0 */
  minCutoff?: number;
  /** Speed coefficient (higher = less lag during rapid motion). Default: 0.007 */
  beta?: number;
  /** Cutoff frequency for derivative smoothing in Hz. Default: 1.0 */
  dCutoff?: number;
}

/**
 * Classic Casiez et al. (2012) 1€ adaptive low-pass filter.
 * Suppresses high-frequency jitter when stationary while eliminating phase lag during fast motion.
 */
export class OneEuroFilter {
  private readonly minCutoff: number;
  private readonly beta: number;
  private readonly dCutoff: number;

  private initialized = false;
  private xPrev = 0;
  private dxPrev = 0;
  private lastTimestampMs: number | null = null;

  constructor(options: OneEuroFilterOptions = {}) {
    this.minCutoff =
      options.minCutoff !== undefined && Number.isFinite(options.minCutoff) && options.minCutoff > 0
        ? options.minCutoff
        : 1.0;
    this.beta =
      options.beta !== undefined && Number.isFinite(options.beta) && options.beta >= 0
        ? options.beta
        : 0.007;
    this.dCutoff =
      options.dCutoff !== undefined && Number.isFinite(options.dCutoff) && options.dCutoff > 0
        ? options.dCutoff
        : 1.0;
  }

  private alpha(cutoffHz: number, dtSec: number): number {
    const r = 2 * Math.PI * cutoffHz * dtSec;
    return r / (r + 1);
  }

  /**
   * Filters a scalar sample at `timestampMs`.
   * Safely guards against NaN/Infinity values and zero or non-monotonic timestamps.
   */
  filter(value: number, timestampMs: number): number {
    if (!Number.isFinite(value)) {
      return this.initialized ? this.xPrev : 0;
    }

    if (!this.initialized) {
      this.initialized = true;
      this.xPrev = value;
      this.dxPrev = 0;
      this.lastTimestampMs = Number.isFinite(timestampMs) ? timestampMs : 0;
      return value;
    }

    if (!Number.isFinite(timestampMs) || this.lastTimestampMs === null) {
      return this.xPrev;
    }

    const dtMs = timestampMs - this.lastTimestampMs;
    if (dtMs <= 0) {
      return this.xPrev;
    }

    const dtSec = dtMs / 1000;
    const dValue = (value - this.xPrev) / dtSec;
    const aD = this.alpha(this.dCutoff, dtSec);
    const edValue = aD * dValue + (1 - aD) * this.dxPrev;

    const cutoff = this.minCutoff + this.beta * Math.abs(edValue);
    const aX = this.alpha(cutoff, dtSec);
    const filtered = aX * value + (1 - aX) * this.xPrev;

    this.xPrev = filtered;
    this.dxPrev = edValue;
    this.lastTimestampMs = timestampMs;
    return filtered;
  }

  reset(): void {
    this.initialized = false;
    this.xPrev = 0;
    this.dxPrev = 0;
    this.lastTimestampMs = null;
  }
}

export interface PoseSmootherOptions {
  /** Filter options for yaw/pitch/roll angles (defaults: minCutoff 1.2, beta 0.02). */
  pose?: OneEuroFilterOptions;
  /** Filter options for mmPerPx scale (defaults: minCutoff 0.6, beta 0.005). */
  scale?: OneEuroFilterOptions;
  /** Filter options for 2D/3D anchor points (defaults: minCutoff 1.4, beta 0.015). */
  anchor?: OneEuroFilterOptions;
}

export interface PoseSmootherInput {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  mmPerPx: number;
  anchors2D?: Record<string, Point2D>;
  anchors3D?: Record<string, Point3D>;
}

export interface SmoothedPoseResult {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  mmPerPx: number;
  anchors2D?: Record<string, Point2D>;
  anchors3D?: Record<string, Point3D>;
}

/**
 * Multi-channel One-Euro smoother for 60fps AR head pose, scale, and 2D/3D anchor points.
 */
export class PoseSmoother {
  private readonly yawFilter: OneEuroFilter;
  private readonly pitchFilter: OneEuroFilter;
  private readonly rollFilter: OneEuroFilter;
  private readonly scaleFilter: OneEuroFilter;
  private readonly anchorOptions: OneEuroFilterOptions;
  private readonly anchor2DFilters = new Map<string, [OneEuroFilter, OneEuroFilter]>();
  private readonly anchor3DFilters = new Map<string, [OneEuroFilter, OneEuroFilter, OneEuroFilter]>();

  constructor(options: PoseSmootherOptions = {}) {
    const poseOpts: OneEuroFilterOptions = {
      minCutoff: 1.2,
      beta: 0.02,
      dCutoff: 1.0,
      ...options.pose,
    };
    const scaleOpts: OneEuroFilterOptions = {
      minCutoff: 0.6,
      beta: 0.005,
      dCutoff: 1.0,
      ...options.scale,
    };
    this.anchorOptions = {
      minCutoff: 1.4,
      beta: 0.015,
      dCutoff: 1.0,
      ...options.anchor,
    };

    this.yawFilter = new OneEuroFilter(poseOpts);
    this.pitchFilter = new OneEuroFilter(poseOpts);
    this.rollFilter = new OneEuroFilter(poseOpts);
    this.scaleFilter = new OneEuroFilter(scaleOpts);
  }

  smoothPoint2D(key: string, pt: Point2D, timestampMs: number): Point2D {
    let pair = this.anchor2DFilters.get(key);
    if (!pair) {
      pair = [new OneEuroFilter(this.anchorOptions), new OneEuroFilter(this.anchorOptions)];
      this.anchor2DFilters.set(key, pair);
    }
    return {
      x: pair[0].filter(pt.x, timestampMs),
      y: pair[1].filter(pt.y, timestampMs),
    };
  }

  smoothPoint3D(key: string, pt: Point3D, timestampMs: number): Point3D {
    let triple = this.anchor3DFilters.get(key);
    if (!triple) {
      triple = [
        new OneEuroFilter(this.anchorOptions),
        new OneEuroFilter(this.anchorOptions),
        new OneEuroFilter(this.anchorOptions),
      ];
      this.anchor3DFilters.set(key, triple);
    }
    return {
      x: triple[0].filter(pt.x, timestampMs),
      y: triple[1].filter(pt.y, timestampMs),
      z: triple[2].filter(pt.z, timestampMs),
    };
  }

  smooth(input: PoseSmootherInput, timestampMs: number = Date.now()): SmoothedPoseResult {
    const result: SmoothedPoseResult = {
      yawDeg: this.yawFilter.filter(input.yawDeg, timestampMs),
      pitchDeg: this.pitchFilter.filter(input.pitchDeg, timestampMs),
      rollDeg: this.rollFilter.filter(input.rollDeg, timestampMs),
      mmPerPx: this.scaleFilter.filter(input.mmPerPx, timestampMs),
    };

    if (input.anchors2D) {
      const out2D: Record<string, Point2D> = {};
      for (const [k, pt] of Object.entries(input.anchors2D)) {
        out2D[k] = this.smoothPoint2D(k, pt, timestampMs);
      }
      result.anchors2D = out2D;
    }

    if (input.anchors3D) {
      const out3D: Record<string, Point3D> = {};
      for (const [k, pt] of Object.entries(input.anchors3D)) {
        out3D[k] = this.smoothPoint3D(k, pt, timestampMs);
      }
      result.anchors3D = out3D;
    }

    return result;
  }

  reset(): void {
    this.yawFilter.reset();
    this.pitchFilter.reset();
    this.rollFilter.reset();
    this.scaleFilter.reset();
    this.anchor2DFilters.forEach(([fx, fy]) => {
      fx.reset();
      fy.reset();
    });
    this.anchor3DFilters.forEach(([fx, fy, fz]) => {
      fx.reset();
      fy.reset();
      fz.reset();
    });
  }
}
