import { describe, expect, it } from "vitest";
import { OneEuroFilter, PoseSmoother } from "./smoother.js";

describe("OneEuroFilter", () => {
  it("passes through the first finite sample unchanged", () => {
    const f = new OneEuroFilter({ minCutoff: 1.0, beta: 0.01 });
    expect(f.filter(42.5, 1000)).toBe(42.5);
  });

  it("attenuates steady-state high-frequency jitter significantly", () => {
    const f = new OneEuroFilter({ minCutoff: 0.8, beta: 0.005, dCutoff: 1.0 });
    const base = 100;
    const noiseAmp = 4.0;
    const outputs: number[] = [];

    // 60 fps alternating ±4 jitter around 100
    for (let i = 0; i < 120; i++) {
      const sample = base + (i % 2 === 0 ? noiseAmp : -noiseAmp);
      outputs.push(f.filter(sample, i * 16.67));
    }

    // Measure peak deviation over the settled second half
    const settled = outputs.slice(60);
    const maxDev = Math.max(...settled.map((v) => Math.abs(v - base)));
    expect(maxDev).toBeLessThan(noiseAmp * 0.25);
  });

  it("tracks a fast step response rapidly without excessive lag when beta > 0", () => {
    const adaptive = new OneEuroFilter({ minCutoff: 0.8, beta: 0.05, dCutoff: 1.0 });
    const staticLowPass = new OneEuroFilter({ minCutoff: 0.8, beta: 0.0, dCutoff: 1.0 });

    // Settle at 0
    for (let i = 0; i < 30; i++) {
      adaptive.filter(0, i * 16.67);
      staticLowPass.filter(0, i * 16.67);
    }

    // Apply fast step jump to 100 and check response after 5 frames (~83ms)
    let outAdaptive = 0;
    let outStatic = 0;
    for (let i = 30; i < 35; i++) {
      outAdaptive = adaptive.filter(100, i * 16.67);
      outStatic = staticLowPass.filter(100, i * 16.67);
    }

    expect(outAdaptive).toBeGreaterThan(75);
    expect(outAdaptive).toBeGreaterThan(outStatic + 25);
  });

  it("handles equal and non-monotonic timestamps safely without NaN or division by zero", () => {
    const f = new OneEuroFilter();
    const first = f.filter(10, 1000);
    expect(first).toBe(10);

    // Equal timestamp returns previous value
    expect(f.filter(50, 1000)).toBe(10);
    // Backwards timestamp returns previous value
    expect(f.filter(80, 950)).toBe(10);
    // Advancing timestamp resumes smoothly
    const next = f.filter(20, 1050);
    expect(Number.isFinite(next)).toBe(true);
    expect(next).toBeGreaterThan(10);
    expect(next).toBeLessThan(20);
  });

  it("is resilient to NaN and Infinity values and timestamps", () => {
    const f = new OneEuroFilter();
    // Before initialization, non-finite returns 0 and does not initialize filter
    expect(f.filter(Number.NaN, 100)).toBe(0);
    expect(f.filter(Number.POSITIVE_INFINITY, 200)).toBe(0);

    // First valid value still passes through cleanly
    expect(f.filter(25, 300)).toBe(25);

    // Subsequent non-finite values hold previous state
    expect(f.filter(Number.NaN, 350)).toBe(25);
    expect(f.filter(Number.NEGATIVE_INFINITY, 400)).toBe(25);
    expect(f.filter(30, Number.NaN)).toBe(25);

    // Next valid sample resumes normally
    const resumed = f.filter(35, 450);
    expect(Number.isFinite(resumed)).toBe(true);
    expect(resumed).toBeGreaterThan(25);
  });

  it("clears internal state on reset()", () => {
    const f = new OneEuroFilter({ minCutoff: 0.5, beta: 0.0 });
    f.filter(10, 100);
    f.filter(20, 116);
    f.reset();

    // After reset, next sample passes through directly even with an earlier timestamp
    expect(f.filter(999, 50)).toBe(999);
  });
});

describe("PoseSmoother", () => {
  it("smooths yaw/pitch/roll/mmPerPx and keyed 2D/3D anchor points cleanly", () => {
    const smoother = new PoseSmoother();

    const first = smoother.smooth(
      {
        yawDeg: 0,
        pitchDeg: 0,
        rollDeg: 0,
        mmPerPx: 0.25,
        anchors2D: { nose: { x: 500, y: 400 } },
        anchors3D: { tip: { x: 0.5, y: 0.4, z: -0.05 } },
      },
      1000
    );

    expect(first.yawDeg).toBe(0);
    expect(first.mmPerPx).toBe(0.25);
    expect(first.anchors2D?.nose).toEqual({ x: 500, y: 400 });
    expect(first.anchors3D?.tip).toEqual({ x: 0.5, y: 0.4, z: -0.05 });

    // Inject a single-frame spike at +16.67ms
    const spiked = smoother.smooth(
      {
        yawDeg: 10,
        pitchDeg: -8,
        rollDeg: 6,
        mmPerPx: 0.35,
        anchors2D: { nose: { x: 540, y: 430 } },
        anchors3D: { tip: { x: 0.6, y: 0.5, z: -0.15 } },
      },
      1016.67
    );

    // Every channel should move partially toward the spike, strongly damped
    expect(spiked.yawDeg).toBeGreaterThan(0);
    expect(spiked.yawDeg).toBeLessThan(5);
    expect(spiked.pitchDeg).toBeLessThan(0);
    expect(spiked.pitchDeg).toBeGreaterThan(-5);
    expect(spiked.rollDeg).toBeGreaterThan(0);
    expect(spiked.rollDeg).toBeLessThan(4);
    expect(spiked.mmPerPx).toBeGreaterThan(0.25);
    expect(spiked.mmPerPx).toBeLessThan(0.27);
    expect(spiked.anchors2D!.nose.x).toBeGreaterThan(500);
    expect(spiked.anchors2D!.nose.x).toBeLessThan(530);
    expect(spiked.anchors3D!.tip.z).toBeLessThan(-0.05);
    expect(spiked.anchors3D!.tip.z).toBeGreaterThan(-0.12);
  });

  it("resets all pose, scale, and 2D/3D anchor channels on reset()", () => {
    const smoother = new PoseSmoother();
    smoother.smooth(
      {
        yawDeg: 15,
        pitchDeg: -5,
        rollDeg: 3,
        mmPerPx: 0.3,
        anchors2D: { cheek: { x: 100, y: 200 } },
        anchors3D: { chin: { x: 0.5, y: 0.8, z: 0.02 } },
      },
      1000
    );

    smoother.reset();

    const afterReset = smoother.smooth(
      {
        yawDeg: -20,
        pitchDeg: 12,
        rollDeg: -8,
        mmPerPx: 0.2,
        anchors2D: { cheek: { x: 300, y: 400 } },
        anchors3D: { chin: { x: 0.1, y: 0.2, z: -0.1 } },
      },
      500
    );

    expect(afterReset.yawDeg).toBe(-20);
    expect(afterReset.pitchDeg).toBe(12);
    expect(afterReset.rollDeg).toBe(-8);
    expect(afterReset.mmPerPx).toBe(0.2);
    expect(afterReset.anchors2D?.cheek).toEqual({ x: 300, y: 400 });
    expect(afterReset.anchors3D?.chin).toEqual({ x: 0.1, y: 0.2, z: -0.1 });
  });
});
