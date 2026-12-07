import { describe, expect, it } from "vitest";
import { LM } from "./landmarks.js";
import {
  buildGridTopology,
  computeRealisticOverlayMesh,
  MESH_COLS,
  MESH_INDEX_COUNT,
  MESH_ROWS,
  MESH_VERTEX_COUNT,
  RealisticOverlayMesh,
} from "./realisticFitMesh.js";
import { OVERLAY_PRESETS } from "./webglOverlayRenderer.js";
import { LiveFaceAnalysis, Point3D } from "./types.js";

function makeSyntheticAnalysis(overrides: {
  yawDeg?: number;
  pitchDeg?: number;
  rollDeg?: number;
  mmPerPx?: number;
  frameWidth?: number;
  frameHeight?: number;
} = {}): LiveFaceAnalysis {
  const yawDeg = overrides.yawDeg ?? 0;
  const pitchDeg = overrides.pitchDeg ?? 0;
  const rollDeg = overrides.rollDeg ?? 0;
  const mmPerPx = overrides.mmPerPx ?? 0.45;
  const frameWidth = overrides.frameWidth ?? 1280;
  const frameHeight = overrides.frameHeight ?? 720;

  const landmarks: Point3D[] = Array.from({ length: LM.TOTAL_WITH_IRIS }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));

  // Place key anatomical landmarks on a realistic normalized face centered at (0.5, 0.5)
  landmarks[LM.FACE_LEFT_CHEEK] = { x: 0.36, y: 0.52, z: 0.04 };
  landmarks[LM.FACE_RIGHT_CHEEK] = { x: 0.64, y: 0.52, z: 0.04 };
  landmarks[LM.FOREHEAD_TOP] = { x: 0.5, y: 0.26, z: 0.01 };
  landmarks[LM.GLABELLA] = { x: 0.5, y: 0.39, z: -0.02 };
  landmarks[LM.NASION_BRIDGE] = { x: 0.5, y: 0.43, z: -0.03 };
  landmarks[LM.NOSE_TIP] = { x: 0.5, y: 0.55, z: -0.08 };
  landmarks[LM.SUBNASALE] = { x: 0.5, y: 0.58, z: -0.04 };
  landmarks[LM.UPPER_LIP_TOP] = { x: 0.5, y: 0.61, z: -0.03 };
  landmarks[LM.MENTOLABIAL_DIP] = { x: 0.5, y: 0.68, z: -0.02 };
  landmarks[LM.CHIN_PROMINENCE] = { x: 0.5, y: 0.72, z: -0.03 };
  landmarks[LM.CHIN_BOTTOM] = { x: 0.5, y: 0.75, z: 0.0 };
  landmarks[LM.LEFT_ALARE] = { x: 0.46, y: 0.56, z: -0.03 };
  landmarks[LM.RIGHT_ALARE] = { x: 0.54, y: 0.56, z: -0.03 };

  return {
    landmarks,
    frameWidth,
    frameHeight,
    headPose: {
      yawDeg,
      pitchDeg,
      rollDeg,
      isFrontAligned: Math.abs(yawDeg) <= 16 && Math.abs(pitchDeg) <= 24,
      isSideProfileAligned: Math.abs(yawDeg) >= 40,
    },
    faceWidthRatio: 0.28,
    irisDiameterPx: 26,
    ipdPx: 140,
    mmPerPx,
    measurements: {
      noseWidthMm: 35,
      noseBridgeToChinDipMm: 86,
      noseBridgeToSubnasaleMm: 52,
      noseUnderLengthMm: 21,
      noseProjectionMm: 23,
      nasalBridgeHeightMm: 10.5,
      noseBridgeWidthMm: 16,
      mouthWidthMm: 50,
      subnasaleToChinDipMm: 34,
      faceWidthMm: 140,
      faceHeightMm: 185,
      interpupillaryDistanceMm: 63,
      intercanthalWidthMm: 32,
      jawWidthMm: 112,
      templeWidthMm: 136,
      facialSymmetryScore: 96,
      nasalBridgeProfile: "MEDIUM",
      noseProjectionProfile: "STANDARD",
      chinProfile: "BALANCED",
      hasSideProfileScan: false,
      calibrationMethod: "IRIS_AUTO",
      confidenceScore: 0.94,
      samplesAveraged: 1,
      timestampMs: 1000,
    },
    guidanceMessage: "Hold steady",
    isDistanceGood: true,
    isCentered: true,
    isReadyForFrontCapture: true,
    isReadyForSideCapture: false,
  };
}

function assertAllFinite(mesh: RealisticOverlayMesh): void {
  const buffers = [
    mesh.positions,
    mesh.shadowPositions,
    mesh.occlusionAlphas,
    mesh.curvatureNormals,
  ];
  for (const buf of buffers) {
    for (let i = 0; i < buf.length; i++) {
      expect(Number.isFinite(buf[i])).toBe(true);
    }
  }
}

function vertexIndex(row: number, col: number): number {
  return row * (MESH_COLS + 1) + col;
}

describe("realisticFitMesh", () => {
  it("builds 12x10 grid topology with 143 vertices and 720 triangle indices", () => {
    expect(MESH_COLS).toBe(12);
    expect(MESH_ROWS).toBe(10);
    expect(MESH_VERTEX_COUNT).toBe(143);
    expect(MESH_INDEX_COUNT).toBe(720);

    const { uvs, indices } = buildGridTopology(MESH_COLS, MESH_ROWS);

    expect(uvs.length).toBe(143 * 2);
    expect(indices.length).toBe(12 * 10 * 6);

    for (let i = 0; i < uvs.length; i++) {
      expect(uvs[i]).toBeGreaterThanOrEqual(0);
      expect(uvs[i]).toBeLessThanOrEqual(1);
    }
    for (let i = 0; i < indices.length; i++) {
      expect(indices[i]).toBeGreaterThanOrEqual(0);
      expect(indices[i]).toBeLessThan(143);
    }

    // Top-left UV is (0, 0), bottom-right UV is (1, 1)
    expect(uvs[0]).toBe(0);
    expect(uvs[1]).toBe(0);
    expect(uvs[uvs.length - 2]).toBe(1);
    expect(uvs[uvs.length - 1]).toBe(1);
  });

  it("scales overlay width proportionally to 1 / mmPerPx when physicalWidthMm is provided", () => {
    const canvasW = 1280;
    const canvasH = 720;
    const midRow = MESH_ROWS / 2;

    const analysisNear = makeSyntheticAnalysis({ mmPerPx: 0.4, yawDeg: 0 });
    const analysisFar = makeSyntheticAnalysis({ mmPerPx: 0.8, yawDeg: 0 });

    const eyewearNear = computeRealisticOverlayMesh(
      analysisNear,
      OVERLAY_PRESETS.EYEWEAR,
      canvasW,
      canvasH,
      2.4,
      { physicalWidthMm: 138 }
    );
    const eyewearFar = computeRealisticOverlayMesh(
      analysisFar,
      OVERLAY_PRESETS.EYEWEAR,
      canvasW,
      canvasH,
      2.4,
      { physicalWidthMm: 138 }
    );

    const spanX = (mesh: RealisticOverlayMesh) => {
      const leftIdx = vertexIndex(midRow, 0) * 2;
      const rightIdx = vertexIndex(midRow, MESH_COLS) * 2;
      return mesh.positions[rightIdx] - mesh.positions[leftIdx];
    };

    const nearWidthPx = spanX(eyewearNear);
    const farWidthPx = spanX(eyewearFar);

    // Exact 1:1 physical scale: (138 / 0.4) * 1.0 = 345 px, (138 / 0.8) * 1.0 = 172.5 px
    expect(nearWidthPx).toBeCloseTo(138 / 0.4, 2);
    expect(farWidthPx).toBeCloseTo(138 / 0.8, 2);
    expect(nearWidthPx / farWidthPx).toBeCloseTo(2.0, 4);

    // Also verify CPAP cushion physical width (96 mm)
    const cpapMesh = computeRealisticOverlayMesh(
      analysisNear,
      OVERLAY_PRESETS.FULL_FACE_MASK,
      canvasW,
      canvasH,
      1.1,
      { physicalWidthMm: 96 }
    );
    expect(spanX(cpapMesh)).toBeCloseTo(96 / 0.4, 2);
  });

  it("shifts nose centerline forward on cylindrical 3D protrusion during +35° vs -35° yaw turns", () => {
    const canvasW = 1280;
    const canvasH = 720;
    const centerVert = vertexIndex(MESH_ROWS / 2, MESH_COLS / 2);

    const frontMesh = computeRealisticOverlayMesh(
      makeSyntheticAnalysis({ yawDeg: 0 }),
      OVERLAY_PRESETS.FULL_FACE_MASK,
      canvasW,
      canvasH,
      1.2
    );
    const yawRightMesh = computeRealisticOverlayMesh(
      makeSyntheticAnalysis({ yawDeg: 35 }),
      OVERLAY_PRESETS.FULL_FACE_MASK,
      canvasW,
      canvasH,
      1.2
    );
    const yawLeftMesh = computeRealisticOverlayMesh(
      makeSyntheticAnalysis({ yawDeg: -35 }),
      OVERLAY_PRESETS.FULL_FACE_MASK,
      canvasW,
      canvasH,
      1.2
    );

    const frontCenterX = frontMesh.positions[centerVert * 2];
    const rightCenterX = yawRightMesh.positions[centerVert * 2];
    const leftCenterX = yawLeftMesh.positions[centerVert * 2];

    // +35° yaw shifts nose centerline toward +X; -35° shifts toward -X
    expect(rightCenterX).toBeGreaterThan(frontCenterX + 10);
    expect(leftCenterX).toBeLessThan(frontCenterX - 10);
    expect(rightCenterX - frontCenterX).toBeCloseTo(frontCenterX - leftCenterX, 2);

    // Curvature normals smoothly span from negative (left) to positive (right) in [-1, 1]
    const leftNormal = frontMesh.curvatureNormals[vertexIndex(5, 0)];
    const centerNormal = frontMesh.curvatureNormals[vertexIndex(5, MESH_COLS / 2)];
    const rightNormal = frontMesh.curvatureNormals[vertexIndex(5, MESH_COLS)];
    expect(leftNormal).toBeLessThan(-0.7);
    expect(centerNormal).toBeCloseTo(0, 4);
    expect(rightNormal).toBeGreaterThan(0.7);
  });

  it("smoothly fades far-side occlusionAlphas on a 45° head turn while keeping near side at 1.0", () => {
    const canvasW = 1280;
    const canvasH = 720;
    const midRow = MESH_ROWS / 2;

    // Head turned +45° (looking right): left side (col 0) is near, right side (col 12) is far
    const turnRightMesh = computeRealisticOverlayMesh(
      makeSyntheticAnalysis({ yawDeg: 45 }),
      OVERLAY_PRESETS.EYEWEAR,
      canvasW,
      canvasH,
      2.2,
      { enableHeadOcclusion: true }
    );

    const nearAlphaRightTurn = turnRightMesh.occlusionAlphas[vertexIndex(midRow, 0)];
    const centerAlphaRightTurn = turnRightMesh.occlusionAlphas[vertexIndex(midRow, MESH_COLS / 2)];
    const farAlphaRightTurn = turnRightMesh.occlusionAlphas[vertexIndex(midRow, MESH_COLS)];

    expect(nearAlphaRightTurn).toBe(1.0);
    expect(centerAlphaRightTurn).toBe(1.0);
    expect(farAlphaRightTurn).toBeLessThan(0.25);
    expect(farAlphaRightTurn).toBeGreaterThanOrEqual(0);

    // Verify monotonic non-increasing fade across the far side (cols 6..12)
    for (let c = MESH_COLS / 2; c < MESH_COLS; c++) {
      const a0 = turnRightMesh.occlusionAlphas[vertexIndex(midRow, c)];
      const a1 = turnRightMesh.occlusionAlphas[vertexIndex(midRow, c + 1)];
      expect(a1).toBeLessThanOrEqual(a0 + 1e-6);
    }

    // Head turned -45° (looking left): right side (col 12) is near, left side (col 0) is far
    const turnLeftMesh = computeRealisticOverlayMesh(
      makeSyntheticAnalysis({ yawDeg: -45 }),
      OVERLAY_PRESETS.EYEWEAR,
      canvasW,
      canvasH,
      2.2,
      { enableHeadOcclusion: true }
    );

    expect(turnLeftMesh.occlusionAlphas[vertexIndex(midRow, MESH_COLS)]).toBe(1.0);
    expect(turnLeftMesh.occlusionAlphas[vertexIndex(midRow, 0)]).toBeLessThan(0.25);

    // Disabling head occlusion keeps all vertices at 1.0
    const noOccMesh = computeRealisticOverlayMesh(
      makeSyntheticAnalysis({ yawDeg: 45 }),
      OVERLAY_PRESETS.EYEWEAR,
      canvasW,
      canvasH,
      2.2,
      { enableHeadOcclusion: false }
    );
    for (let i = 0; i < noOccMesh.occlusionAlphas.length; i++) {
      expect(noOccMesh.occlusionAlphas[i]).toBe(1.0);
    }
  });

  it("produces zero NaN or Infinity values across all presets and edge-case inputs", () => {
    const presets = Object.values(OVERLAY_PRESETS);
    const poses = [
      { yawDeg: 0, pitchDeg: 0, rollDeg: 0 },
      { yawDeg: 65, pitchDeg: -30, rollDeg: 25 },
      { yawDeg: -65, pitchDeg: 30, rollDeg: -25 },
      { yawDeg: Number.NaN, pitchDeg: Number.POSITIVE_INFINITY, rollDeg: Number.NEGATIVE_INFINITY },
    ];

    for (const preset of presets) {
      for (const pose of poses) {
        const mesh = computeRealisticOverlayMesh(
          makeSyntheticAnalysis({ ...pose, mmPerPx: 0 }),
          preset,
          1280,
          720,
          Number.NaN,
          { physicalWidthMm: 138 }
        );

        expect(mesh.vertexCount).toBe(143);
        expect(mesh.positions.length).toBe(286);
        expect(mesh.shadowPositions.length).toBe(286);
        expect(mesh.occlusionAlphas.length).toBe(143);
        expect(mesh.curvatureNormals.length).toBe(143);
        assertAllFinite(mesh);
      }
    }
  });
});
