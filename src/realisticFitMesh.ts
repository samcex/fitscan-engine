import { LM } from "./landmarks.js";
import { LiveFaceAnalysis, OverlayPlacementSpec, Point3D } from "./types.js";

/** Horizontal subdivisions of the curved anatomical overlay mesh (13 columns of vertices). */
export const MESH_COLS = 12;

/** Vertical subdivisions of the curved anatomical overlay mesh (11 rows of vertices). */
export const MESH_ROWS = 10;

/** Total vertices in the default 12x10 curved overlay mesh (13 * 11 = 143). */
export const MESH_VERTEX_COUNT = (MESH_COLS + 1) * (MESH_ROWS + 1);

/** Total triangle indices in the default 12x10 curved overlay mesh (12 * 10 * 6 = 720). */
export const MESH_INDEX_COUNT = MESH_COLS * MESH_ROWS * 6;

/**
 * Room/ambient lighting estimate used by the WebGL fragment shader to match
 * wearable shading, ambient tint, specular sheen, and contact shadow intensity
 * to the live camera environment.
 */
export interface LightingEstimate {
  /** Normalized RGB ambient tint in [0, 2] (defaults to [1, 1, 1]). */
  ambientRgb?: [number, number, number];
  /** Overall scene brightness multiplier (defaults to 1.0). */
  brightness?: number;
  /** Subtle directional specular/Fresnel sheen strength for lenses/silicone (defaults to 0.14). */
  specularStrength?: number;
  /** Grounded contact shadow alpha multiplier (defaults to 0.26). */
  shadowStrength?: number;
}

/** Optional pre-smoothed pose & 2D anchor overrides (e.g. from PoseSmoother). */
export interface SmoothedPoseOverride {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  leftCheek?: { x: number; y: number };
  rightCheek?: { x: number; y: number };
  topAnchor?: { x: number; y: number };
  bottomAnchor?: { x: number; y: number };
}

/** Options controlling physical sizing, curvature, and head-turn occlusion of the overlay mesh. */
export interface RealisticMeshOptions {
  /** Additional width multiplier (default 1.0). */
  wScale?: number;
  /** Additional height multiplier (default 1.0). */
  hScale?: number;
  /**
   * Optional real-world physical width of the product in millimeters
   * (e.g. 138 mm for sunglasses or 96 mm for a CPAP cushion).
   * When provided and `analysis.mmPerPx > 0`, the overlay renders at 1:1 physical scale.
   */
  physicalWidthMm?: number;
  /**
   * Smoothly fade far-side straps/temple edges behind the cheek/head silhouette
   * during head yaw turns so overlays never float past the far cheek. Default: true.
   */
  enableHeadOcclusion?: boolean;
  /** Optional pre-smoothed pose & 2D anchors supplied by a caller's PoseSmoother. */
  smoothedPose?: SmoothedPoseOverride;
}

/** Static UV and triangle index topology for a subdivided grid mesh. */
export interface GridTopology {
  uvs: Float32Array;
  indices: Uint16Array;
}

/** Per-frame deformed 3D-projected overlay mesh buffers ready for WebGL upload. */
export interface RealisticOverlayMesh {
  /** Screen-space vertex positions (vertexCount * 2 floats: [x0, y0, x1, y1, ...]). */
  positions: Float32Array;
  /** Anatomically grounded contact shadow vertex positions (vertexCount * 2 floats). */
  shadowPositions: Float32Array;
  /** Per-vertex visibility weights in [0, 1] for far-side cheek/head silhouette occlusion. */
  occlusionAlphas: Float32Array;
  /** Per-vertex normalized horizontal curvature in [-1, +1] for specular/Fresnel shading. */
  curvatureNormals: Float32Array;
  cols: number;
  rows: number;
  vertexCount: number;
}

const clamp = (v: number, lo: number, hi: number): number =>
  Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : lo;

const smoothstep = (edge0: number, edge1: number, x: number): number => {
  if (edge1 === edge0) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
};

/**
 * Builds static UV coordinates and triangle indices for a `cols x rows` grid.
 * Produces `(cols + 1) * (rows + 1)` vertices and `cols * rows * 6` triangle indices.
 */
export function buildGridTopology(
  cols: number = MESH_COLS,
  rows: number = MESH_ROWS
): GridTopology {
  const safeCols = Math.max(1, Math.floor(Number.isFinite(cols) ? cols : MESH_COLS));
  const safeRows = Math.max(1, Math.floor(Number.isFinite(rows) ? rows : MESH_ROWS));

  const stride = safeCols + 1;
  const vertCount = stride * (safeRows + 1);
  const uvs = new Float32Array(vertCount * 2);
  const indices = new Uint16Array(safeCols * safeRows * 6);

  let uvIdx = 0;
  for (let r = 0; r <= safeRows; r++) {
    const v = r / safeRows;
    for (let c = 0; c <= safeCols; c++) {
      uvs[uvIdx++] = c / safeCols;
      uvs[uvIdx++] = v;
    }
  }

  let idx = 0;
  for (let r = 0; r < safeRows; r++) {
    for (let c = 0; c < safeCols; c++) {
      const i00 = r * stride + c;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;

      indices[idx++] = i00;
      indices[idx++] = i10;
      indices[idx++] = i01;

      indices[idx++] = i10;
      indices[idx++] = i11;
      indices[idx++] = i01;
    }
  }

  return { uvs, indices };
}

function safeLandmark2D(
  lm: Point3D[],
  idx: number,
  fw: number,
  fh: number,
  coverScale: number,
  offsetX: number,
  offsetY: number
): { x: number; y: number } {
  const p = lm[idx];
  const lx = p && Number.isFinite(p.x) ? p.x : 0.5;
  const ly = p && Number.isFinite(p.y) ? p.y : 0.5;
  return {
    x: lx * fw * coverScale + offsetX,
    y: ly * fh * coverScale + offsetY,
  };
}

/**
 * Computes 3-band anatomical vertical protrusion weight for a normalized row `v in [0, 1]`.
 * Top-arch masks soften protrusion along the crown/forehead band (v in [0, 0.35]),
 * ramp across the temple/cheek band (v in [0.35, 0.65]), and peak at the nasal/oral cushion (v in [0.65, 1]).
 */
function computeVerticalCushionWeight(v: number, isArch: boolean): number {
  if (isArch) {
    if (v <= 0.35) {
      const u = v / 0.35;
      return 0.28 + 0.27 * (u * u * (3 - 2 * u));
    }
    if (v <= 0.65) {
      const u = (v - 0.35) / 0.3;
      return 0.55 + 0.42 * (u * u * (3 - 2 * u));
    }
    const u = (v - 0.65) / 0.35;
    return 0.97 + 0.03 * Math.sin(u * Math.PI) - 0.06 * u;
  }
  const t = v * 2 - 1;
  return 1.0 - 0.12 * t * t;
}

/**
 * Computes the 12x10 (143-vertex) anatomically curved, 1:1 physically scaled,
 * head-turn-occluded wearable overlay mesh in pure TypeScript (no WebGL dependency).
 */
export function computeRealisticOverlayMesh(
  analysis: LiveFaceAnalysis,
  placement: OverlayPlacementSpec,
  canvasW: number,
  canvasH: number,
  textureAspect: number,
  opts: RealisticMeshOptions = {}
): RealisticOverlayMesh {
  const cols = MESH_COLS;
  const rows = MESH_ROWS;
  const vertexCount = (cols + 1) * (rows + 1);

  const positions = new Float32Array(vertexCount * 2);
  const shadowPositions = new Float32Array(vertexCount * 2);
  const occlusionAlphas = new Float32Array(vertexCount);
  const curvatureNormals = new Float32Array(vertexCount);

  const safeCanvasW = Number.isFinite(canvasW) && canvasW > 0 ? canvasW : 1;
  const safeCanvasH = Number.isFinite(canvasH) && canvasH > 0 ? canvasH : 1;
  const fw =
    Number.isFinite(analysis.frameWidth) && analysis.frameWidth > 0
      ? analysis.frameWidth
      : safeCanvasW;
  const fh =
    Number.isFinite(analysis.frameHeight) && analysis.frameHeight > 0
      ? analysis.frameHeight
      : safeCanvasH;

  const coverScale = Math.max(safeCanvasW / fw, safeCanvasH / fh);
  const offsetX = (safeCanvasW - fw * coverScale) / 2;
  const offsetY = (safeCanvasH - fh * coverScale) / 2;

  const lm = Array.isArray(analysis.landmarks) ? analysis.landmarks : [];
  const pt = (idx: number) => safeLandmark2D(lm, idx, fw, fh, coverScale, offsetX, offsetY);

  const leftCheek = pt(LM.FACE_LEFT_CHEEK);
  const rightCheek = pt(LM.FACE_RIGHT_CHEEK);
  const forehead = pt(LM.FOREHEAD_TOP);
  const glabella = pt(LM.GLABELLA);
  const nasion = pt(LM.NASION_BRIDGE);
  const noseTip = pt(LM.NOSE_TIP);
  const subnasale = pt(LM.SUBNASALE);
  const upperLip = pt(LM.UPPER_LIP_TOP);
  const chinDip = pt(LM.MENTOLABIAL_DIP);
  const chinProm = pt(LM.CHIN_PROMINENCE);
  const leftAlare = pt(LM.LEFT_ALARE);
  const rightAlare = pt(LM.RIGHT_ALARE);
  const cheekMid = {
    x: (leftCheek.x + rightCheek.x) / 2,
    y: (leftCheek.y + rightCheek.y) / 2,
  };

  const topAnchorPt =
    placement.topAnchor === "CROWN_ABOVE_FOREHEAD"
      ? forehead
      : placement.topAnchor === "GLABELLA"
        ? glabella
        : placement.topAnchor === "NASION_BRIDGE"
          ? nasion
          : placement.topAnchor === "NOSE_TIP"
            ? noseTip
            : { x: (leftAlare.x + rightAlare.x) / 2, y: (leftAlare.y + rightAlare.y) / 2 };

  const bottomAnchorPt =
    placement.bottomAnchor === "CHIN_PROMINENCE"
      ? chinProm
      : placement.bottomAnchor === "CHIN_DIP"
        ? chinDip
        : placement.bottomAnchor === "UPPER_LIP"
          ? upperLip
          : placement.bottomAnchor === "CHEEKBONE_LINE"
            ? cheekMid
            : subnasale;

  const smoothed = opts.smoothedPose;
  const effLeftCheek = smoothed?.leftCheek ?? leftCheek;
  const effRightCheek = smoothed?.rightCheek ?? rightCheek;
  const effTopAnchor = smoothed?.topAnchor ?? topAnchorPt;
  const effBottomAnchor = smoothed?.bottomAnchor ?? bottomAnchorPt;

  const rawYaw = smoothed?.yawDeg ?? analysis.headPose?.yawDeg ?? 0;
  const rawPitch = smoothed?.pitchDeg ?? analysis.headPose?.pitchDeg ?? 0;
  const rawRoll = smoothed?.rollDeg ?? analysis.headPose?.rollDeg ?? 0;

  const yawDeg = clamp(rawYaw, -85, 85);
  const pitchDeg = clamp(rawPitch, -50, 50);
  const rollDeg = clamp(rawRoll, -65, 65);

  const faceWidthPx = Math.max(
    Math.hypot(effRightCheek.x - effLeftCheek.x, effRightCheek.y - effLeftCheek.y),
    80
  );

  const rollRad = (rollDeg * Math.PI) / 180;
  const ux = Math.cos(rollRad);
  const uy = Math.sin(rollRad);
  const vx = -uy;
  const vy = ux;

  const yawRad = (yawDeg * Math.PI) / 180;
  const pitchRad = (pitchDeg * Math.PI) / 180;
  const sinYaw = Math.sin(yawRad);
  const sinPitch = Math.sin(pitchRad);

  const topOffset = Number.isFinite(placement.topOffsetFaceFrac) ? placement.topOffsetFaceFrac : 0;
  const bottomOffset = Number.isFinite(placement.bottomOffsetFaceFrac)
    ? placement.bottomOffsetFaceFrac
    : 0;

  const rawTop = {
    x: effTopAnchor.x + vx * (topOffset * faceWidthPx),
    y: effTopAnchor.y + vy * (topOffset * faceWidthPx),
  };
  const rawBottom = {
    x: effBottomAnchor.x + vx * (bottomOffset * faceWidthPx),
    y: effBottomAnchor.y + vy * (bottomOffset * faceWidthPx),
  };

  const center = {
    x: (rawTop.x + rawBottom.x) / 2,
    y: (rawTop.y + rawBottom.y) / 2,
  };
  const targetSpanH = Math.max(
    Math.hypot(rawBottom.x - rawTop.x, rawBottom.y - rawTop.y),
    faceWidthPx * 0.25
  );

  const wScale = Number.isFinite(opts.wScale) && (opts.wScale ?? 1) > 0 ? opts.wScale! : 1.0;
  const hScale = Number.isFinite(opts.hScale) && (opts.hScale ?? 1) > 0 ? opts.hScale! : 1.0;
  const safeAspect = Number.isFinite(textureAspect) && textureAspect > 0.05 ? textureAspect : 1.0;

  const hasPhysicalWidth =
    typeof opts.physicalWidthMm === "number" &&
    Number.isFinite(opts.physicalWidthMm) &&
    opts.physicalWidthMm > 0 &&
    Number.isFinite(analysis.mmPerPx) &&
    analysis.mmPerPx > 0;

  const widthFactor =
    Number.isFinite(placement.widthFactorOfFace) && placement.widthFactorOfFace > 0
      ? placement.widthFactorOfFace
      : 1.0;

  const baseW = hasPhysicalWidth
    ? (opts.physicalWidthMm! / analysis.mmPerPx) * coverScale * wScale
    : faceWidthPx * widthFactor * wScale;

  const aspectH = baseW / safeAspect;
  const isArch = Boolean(placement.isTopArch);

  const finalH = isArch
    ? (targetSpanH * 0.72 + aspectH * 0.28) * (0.65 + 0.35 * hScale)
    : (targetSpanH * 0.55 + aspectH * 0.45) * hScale;

  // Preserve exact 1:1 physical width when physicalWidthMm is explicitly specified.
  const finalW =
    isArch && !hasPhysicalWidth
      ? baseW * (0.8 + 0.2 * (finalH / Math.max(aspectH, 1)))
      : baseW;

  const halfW = finalW / 2;
  const halfH = finalH / 2;

  // Cylindrical face wrap parameters
  const maxWrapAngle = 1.08; // ~61.9 deg half-arc around the front face cylinder
  const sinMax = Math.sin(maxWrapAngle);
  const cosMax = Math.cos(maxWrapAngle);
  const invOneMinusCosMax = 1 / (1 - cosMax);
  const cylRadius = halfW / sinMax;

  // Blended yaw for asymmetric cylindrical perspective foreshortening
  const yawBlend = yawRad * 0.55;
  const sinYawBlend = Math.sin(yawBlend);

  const centerProtrusionFrac = Number.isFinite(placement.centerProtrusionFrac)
    ? placement.centerProtrusionFrac
    : 0.12;
  const cheekWrapBackY = faceWidthPx * 0.025;
  const baseShadowY = clamp(faceWidthPx * 0.022, 3, 12);
  const enableHeadOcclusion = opts.enableHeadOcclusion ?? true;

  // Far-cheek silhouette coordinate along the head's local u-axis (for extra silhouette clipping)
  const leftCheekProjU = (effLeftCheek.x - center.x) * ux + (effLeftCheek.y - center.y) * uy;
  const rightCheekProjU = (effRightCheek.x - center.x) * ux + (effRightCheek.y - center.y) * uy;
  const minCheekU = Math.min(leftCheekProjU, rightCheekProjU);
  const maxCheekU = Math.max(leftCheekProjU, rightCheekProjU);
  const yawTurnRatio = smoothstep(10, 35, Math.abs(yawDeg));

  let vIdx = 0;
  let pIdx = 0;

  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    const t = v * 2 - 1;
    const cushionWeight = computeVerticalCushionWeight(v, isArch);
    const protrusionMag = faceWidthPx * centerProtrusionFrac * cushionWeight;

    // Gentle vertical wrap: bottom chin/lip curves slightly back compared to mid-face
    const verticalWrapScale = 1 - 0.35 * Math.max(0, t);

    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const s = u * 2 - 1; // -1 (left) .. 0 (nose centerline) .. +1 (right)
      const theta = s * maxWrapAngle;

      // Smooth cosine dome depth profile: 1 at nose bridge (s=0), 0 at outer wrap edges (s=±1)
      const protrusionProfile = clamp((Math.cos(theta) - cosMax) * invOneMinusCosMax, 0, 1);

      // Cylindrical horizontal projection with asymmetric left/right foreshortening on yaw turns:
      // At yaw = 0, sin(theta) / sin(maxWrapAngle) maps s = ±1 to exactly ±halfW.
      const xCyl = cylRadius * (Math.sin(theta + yawBlend) - sinYawBlend);

      // 3D yaw/pitch protrusion parallax along nose centerline + subtle edge wrap-back
      const relDepth = protrusionProfile - 0.18;
      const dx3d = sinYaw * protrusionMag * relDepth;
      const dy3d =
        -sinPitch * (protrusionMag * 0.65) * protrusionProfile +
        cheekWrapBackY * (1 - protrusionProfile) * verticalWrapScale;

      // Subtle crown arch curve for top-arch masks (e.g. AirFit P30i / N30i / F30i)
      const archCrownLift =
        isArch && v < 0.35
          ? -faceWidthPx * 0.018 * (1 - v / 0.35) * protrusionProfile
          : 0;

      const localX = xCyl + dx3d;
      const localY = t * halfH + dy3d + archCrownLift;

      const px = center.x + ux * localX + vx * localY;
      const py = center.y + uy * localX + vy * localY;

      positions[pIdx] = px;
      positions[pIdx + 1] = py;

      // Anatomically grounded contact shadow: tighter at skin contact, deeper under protruding bridge
      const shadowOffsetX = -sinYaw * faceWidthPx * 0.012 * protrusionProfile;
      const shadowOffsetY = baseShadowY * (0.7 + 0.5 * protrusionProfile);
      shadowPositions[pIdx] = px + shadowOffsetX;
      shadowPositions[pIdx + 1] = py + shadowOffsetY;

      // View-dependent horizontal curvature normal in [-1, +1] for specular/Fresnel shading
      curvatureNormals[vIdx] = clamp(Math.sin(theta + yawRad * 0.45), -1, 1);

      // Cheek / head silhouette occlusion on yaw turns:
      // In computeHeadPose(), yawDeg > 0 means nose turns toward +X (right), so the far side is s > 0
      // and the near side is s < 0. Conversely for yawDeg < 0, the far side is s < 0.
      let occ = 1.0;
      if (enableHeadOcclusion) {
        // 1. Cylindrical horizon facing factor cos(theta + yawRad):
        // At yaw = 0, min facing is cos(1.08) ≈ 0.47 > 0.38 -> occ = 1.0 everywhere.
        // At yaw = ±45°, far edge theta + yaw ≈ ±107° -> cos < 0 -> fades smoothly to 0.
        const facing = Math.cos(theta + yawRad);
        const horizonOcc = smoothstep(-0.08, 0.38, facing);

        // 2. Far-cheek silhouette clamp: prevents straps/temples from floating past the far cheek edge
        let cheekOcc = 1.0;
        if (yawTurnRatio > 0) {
          const isFarSide = (yawDeg > 0 && s > 0) || (yawDeg < 0 && s < 0);
          if (isFarSide) {
            const overshoot =
              yawDeg > 0 ? localX - maxCheekU : minCheekU - localX;
            if (overshoot > 0) {
              const fadeSpan = Math.max(faceWidthPx * 0.18, 12);
              const rawCheekOcc = 1 - smoothstep(0, fadeSpan, overshoot);
              cheekOcc = 1 - yawTurnRatio * (1 - rawCheekOcc);
            }
          }
        }

        occ = clamp(horizonOcc * cheekOcc, 0, 1);
      }

      occlusionAlphas[vIdx] = occ;

      vIdx += 1;
      pIdx += 2;
    }
  }

  return {
    positions,
    shadowPositions,
    occlusionAlphas,
    curvatureNormals,
    cols,
    rows,
    vertexCount,
  };
}
