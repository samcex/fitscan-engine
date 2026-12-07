import { describe, expect, it } from "vitest";
import { analyzeFrame } from "./faceGeometryEngine.js";
import { LM } from "./landmarks.js";
import { ScanSession } from "./scanSession.js";
import { LiveFaceAnalysis, Point3D } from "./types.js";

function makeSyntheticLandmarks(yawShift = 0): Point3D[] {
  const pxPerMm = 4;
  const pts: Point3D[] = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));
  const mmX = (v: number) => 0.5 + (v * pxPerMm) / 1000;
  const mmY = (v: number) => 0.45 + (v * pxPerMm) / 1000;
  const mmZ = (v: number) => -(v * pxPerMm) / 1000;

  const halfIpd = 31.5;
  const ir = 5.85;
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

  pts[LM.LEFT_EYE_OUTER] = { x: mmX(-45.5), y: mmY(0), z: 0 };
  pts[LM.LEFT_EYE_INNER] = { x: mmX(-17.5), y: mmY(0), z: 0 };
  pts[LM.RIGHT_EYE_INNER] = { x: mmX(17.5), y: mmY(0), z: 0 };
  pts[LM.RIGHT_EYE_OUTER] = { x: mmX(45.5), y: mmY(0), z: 0 };

  pts[LM.NASION_BRIDGE] = { x: mmX(0), y: mmY(0), z: mmZ(10.5) };
  pts[LM.UPPER_BRIDGE] = { x: mmX(yawShift * 0.4), y: mmY(6), z: mmZ(10.5) };
  pts[LM.SUBNASALE] = { x: mmX(0), y: mmY(52), z: 0 };
  pts[LM.NOSE_TIP] = { x: mmX(yawShift), y: mmY(48), z: mmZ(19) };
  pts[LM.LEFT_ALARE] = { x: mmX(-19.5), y: mmY(52), z: 0 };
  pts[LM.RIGHT_ALARE] = { x: mmX(19.5), y: mmY(52), z: 0 };
  pts[LM.LEFT_NOSTRIL_RIM] = pts[LM.LEFT_ALARE];
  pts[LM.RIGHT_NOSTRIL_RIM] = pts[LM.RIGHT_ALARE];
  pts[LM.LEFT_BRIDGE_WALL] = { x: mmX(-9), y: mmY(4), z: 0 };
  pts[LM.RIGHT_BRIDGE_WALL] = { x: mmX(9), y: mmY(4), z: 0 };

  pts[LM.MOUTH_LEFT] = { x: mmX(-26), y: mmY(74), z: 0 };
  pts[LM.MOUTH_RIGHT] = { x: mmX(26), y: mmY(74), z: 0 };
  pts[LM.MENTOLABIAL_DIP] = { x: mmX(0), y: mmY(92), z: 0 };
  pts[LM.CHIN_PROMINENCE] = { x: mmX(0), y: mmY(102), z: mmZ(4) };
  pts[LM.CHIN_BOTTOM] = { x: mmX(0), y: mmY(116), z: 0 };

  pts[LM.FOREHEAD_TOP] = { x: mmX(0), y: mmY(-70), z: 0 };
  pts[LM.FACE_LEFT_CHEEK] = { x: mmX(-70), y: mmY(18), z: 0 };
  pts[LM.FACE_RIGHT_CHEEK] = { x: mmX(70), y: mmY(18), z: 0 };
  pts[LM.JAW_LEFT] = { x: mmX(-56), y: mmY(78), z: 0 };
  pts[LM.JAW_RIGHT] = { x: mmX(56), y: mmY(78), z: 0 };
  pts[LM.TEMPLE_LEFT] = { x: mmX(-68), y: mmY(-16), z: 0 };
  pts[LM.TEMPLE_RIGHT] = { x: mmX(68), y: mmY(-16), z: 0 };
  return pts;
}

function makeFrontFrame(overrides?: Partial<LiveFaceAnalysis>): LiveFaceAnalysis {
  const base = analyzeFrame(makeSyntheticLandmarks(0), 1000, 1000)!;
  return {
    ...base,
    ...overrides,
    measurements: {
      ...base.measurements,
      ...(overrides?.measurements ?? {}),
    },
  };
}

function makeSideFrame(overrides?: Partial<LiveFaceAnalysis>): LiveFaceAnalysis {
  const base = analyzeFrame(makeSyntheticLandmarks(42), 1000, 1000)!;
  return {
    ...base,
    headPose: {
      ...base.headPose,
      yawDeg: 45,
      isFrontAligned: false,
      isSideProfileAligned: true,
    },
    isReadyForFrontCapture: false,
    isReadyForSideCapture: true,
    ...overrides,
  };
}

describe("ScanSession State Machine", () => {
  it("completes full lifecycle IDLE -> start() -> FRONT_CAPTURE -> SIDE_PROFILE_CAPTURE -> COMPLETE", () => {
    const session = new ScanSession({ frontTargetFrames: 4, sideTargetFrames: 3 });

    expect(session.getSnapshot().stage).toBe("IDLE");
    expect(session.getSnapshot().frontProgress).toBe(0);

    const started = session.start();
    expect(started.stage).toBe("FRONT_CAPTURE");

    for (let i = 1; i <= 3; i++) {
      const snap = session.pushFrame(makeFrontFrame());
      expect(snap.stage).toBe("FRONT_CAPTURE");
      expect(snap.frontProgress).toBeCloseTo(i / 4, 3);
    }

    const lockedFront = session.pushFrame(makeFrontFrame());
    expect(lockedFront.stage).toBe("SIDE_PROFILE_CAPTURE");
    expect(lockedFront.frontProgress).toBe(1);
    expect(lockedFront.frontalMeasurements).not.toBeNull();
    expect(lockedFront.lockedFrontalMmPerPx).toBeGreaterThan(0);

    // Non-side frame during SIDE_PROFILE_CAPTURE does not advance sideProgress
    const waitingSide = session.pushFrame(makeFrontFrame());
    expect(waitingSide.stage).toBe("SIDE_PROFILE_CAPTURE");
    expect(waitingSide.sideProgress).toBe(0);

    for (let i = 1; i <= 2; i++) {
      const snap = session.pushFrame(makeSideFrame());
      expect(snap.stage).toBe("SIDE_PROFILE_CAPTURE");
      expect(snap.sideProgress).toBeCloseTo(i / 3, 3);
    }

    const done = session.pushFrame(makeSideFrame());
    expect(done.stage).toBe("COMPLETE");
    expect(done.sideProgress).toBe(1);
    expect(done.finalMeasurements).not.toBeNull();
    expect(done.finalMeasurements!.hasSideProfileScan).toBe(true);

    // Extra frames after COMPLETE are no-ops
    const afterDone = session.pushFrame(makeFrontFrame());
    expect(afterDone.stage).toBe("COMPLETE");
    expect(afterDone.finalMeasurements).toBe(done.finalMeasurements);
  });

  it("rejects low-confidence frontal frames below minFrontConfidence", () => {
    const session = new ScanSession({ frontTargetFrames: 3, minFrontConfidence: 0.8 });
    session.start();

    const lowConf = makeFrontFrame({
      measurements: {
        ...makeFrontFrame().measurements,
        confidenceScore: 0.65,
      },
    });
    const snap = session.pushFrame(lowConf);
    expect(snap.frontProgress).toBe(0);
    expect(snap.stage).toBe("FRONT_CAPTURE");
  });

  it("applies graceful -1 decay on brief front wobble instead of resetting to 0", () => {
    const session = new ScanSession({ frontTargetFrames: 5 });
    session.start();

    session.pushFrame(makeFrontFrame());
    session.pushFrame(makeFrontFrame());
    session.pushFrame(makeFrontFrame());
    expect(session.getSnapshot().frontProgress).toBeCloseTo(3 / 5, 3);

    // Brief wobble (not aligned) decays by 1 frame (3 -> 2), not reset to 0
    const wobble = makeFrontFrame({ isReadyForFrontCapture: false, guidanceMessage: "Hold still" });
    const afterWobble = session.pushFrame(wobble);
    expect(afterWobble.frontProgress).toBeCloseTo(2 / 5, 3);
    expect(afterWobble.guidance).toBe("Hold still");
  });

  it("locks median frontal mmPerPx (rejecting scale outliers) and uses it in side-profile capture", () => {
    const session = new ScanSession({ frontTargetFrames: 5, sideTargetFrames: 2 });
    session.start();

    const scales = [0.24, 0.25, 0.99, 0.25, 0.26];
    let snap = session.getSnapshot();
    for (const s of scales) {
      snap = session.pushFrame(makeFrontFrame({ mmPerPx: s }));
    }

    expect(snap.stage).toBe("SIDE_PROFILE_CAPTURE");
    expect(snap.lockedFrontalMmPerPx).toBeCloseTo(0.25, 4);

    // Complete side profile with locked scale
    session.pushFrame(makeSideFrame());
    const done = session.pushFrame(makeSideFrame());
    expect(done.stage).toBe("COMPLETE");
    expect(done.finalMeasurements?.hasSideProfileScan).toBe(true);
  });

  it("transitions directly to COMPLETE when enableSideProfile is false", () => {
    const session = new ScanSession({ frontTargetFrames: 2, enableSideProfile: false });
    session.pushFrame(makeFrontFrame()); // auto-starts from IDLE
    const done = session.pushFrame(makeFrontFrame());

    expect(done.stage).toBe("COMPLETE");
    expect(done.finalMeasurements).not.toBeNull();
    expect(done.finalMeasurements?.hasSideProfileScan).toBe(false);
    expect(done.sideProgress).toBe(0);
  });

  it("supports captureManual(), skipSideProfile(), and reset()", () => {
    const session = new ScanSession({ frontTargetFrames: 8, sideTargetFrames: 6 });

    // Manual capture from IDLE locks front immediately and moves to SIDE_PROFILE_CAPTURE
    const afterFrontManual = session.captureManual(makeFrontFrame());
    expect(afterFrontManual.stage).toBe("SIDE_PROFILE_CAPTURE");
    expect(afterFrontManual.frontalMeasurements).not.toBeNull();

    // Skip side profile finishes with frontal measurements
    const skipped = session.skipSideProfile();
    expect(skipped.stage).toBe("COMPLETE");
    expect(skipped.finalMeasurements).toBe(afterFrontManual.frontalMeasurements);
    expect(skipped.finalMeasurements?.hasSideProfileScan).toBe(false);

    // Reset clears everything back to IDLE
    const resetSnap = session.reset();
    expect(resetSnap.stage).toBe("IDLE");
    expect(resetSnap.frontProgress).toBe(0);
    expect(resetSnap.sideProgress).toBe(0);
    expect(resetSnap.lockedFrontalMmPerPx).toBeNull();
    expect(resetSnap.frontalMeasurements).toBeNull();
    expect(resetSnap.finalMeasurements).toBeNull();

    // Manual capture through both stages
    session.captureManual(makeFrontFrame());
    const manualDone = session.captureManual(makeSideFrame());
    expect(manualDone.stage).toBe("COMPLETE");
    expect(manualDone.finalMeasurements?.hasSideProfileScan).toBe(true);
  });

  it("guards constructor options against NaN/Infinity target frame counts", () => {
    const session = new ScanSession({
      frontTargetFrames: Number.NaN,
      sideTargetFrames: Number.POSITIVE_INFINITY,
      minFrontConfidence: Number.NaN,
      enableSideProfile: false,
    });
    for (let i = 0; i < 8; i++) {
      session.pushFrame(makeFrontFrame());
    }
    const snap = session.getSnapshot();
    expect(snap.stage).toBe("COMPLETE");
    expect(snap.frontProgress).toBe(1);
  });
});
