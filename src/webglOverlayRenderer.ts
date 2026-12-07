import { LiveFaceAnalysis, OverlayAssetSpec, OverlayPlacementSpec } from "./types";
import { LM } from "./landmarks";

/** Ready-to-use placement presets for common wearable verticals. */
export const OVERLAY_PRESETS: Record<
  "EYEWEAR" | "SKI_GOGGLES" | "FULL_FACE_MASK" | "HALF_MASK" | "TOP_ARCH_MASK",
  OverlayPlacementSpec
> = {
  EYEWEAR: {
    widthFactorOfFace: 0.96,
    topAnchor: "GLABELLA",
    bottomAnchor: "CHEEKBONE_LINE",
    topOffsetFaceFrac: -0.04,
    bottomOffsetFaceFrac: 0.04,
    centerProtrusionFrac: 0.1,
  },
  SKI_GOGGLES: {
    widthFactorOfFace: 1.12,
    topAnchor: "GLABELLA",
    bottomAnchor: "CHEEKBONE_LINE",
    topOffsetFaceFrac: -0.14,
    bottomOffsetFaceFrac: 0.12,
    centerProtrusionFrac: 0.16,
  },
  FULL_FACE_MASK: {
    widthFactorOfFace: 1.08,
    topAnchor: "NASION_BRIDGE",
    bottomAnchor: "CHIN_PROMINENCE",
    topOffsetFaceFrac: -0.06,
    bottomOffsetFaceFrac: 0.08,
    centerProtrusionFrac: 0.2,
  },
  HALF_MASK: {
    widthFactorOfFace: 1.02,
    topAnchor: "NASION_BRIDGE",
    bottomAnchor: "UPPER_LIP",
    topOffsetFaceFrac: -0.05,
    bottomOffsetFaceFrac: 0.08,
    centerProtrusionFrac: 0.18,
  },
  TOP_ARCH_MASK: {
    widthFactorOfFace: 1.24,
    topAnchor: "CROWN_ABOVE_FOREHEAD",
    bottomAnchor: "CHIN_PROMINENCE",
    topOffsetFaceFrac: -0.34,
    bottomOffsetFaceFrac: 0.06,
    centerProtrusionFrac: 0.18,
    isTopArch: true,
  },
};

const VERT_SRC = `
attribute vec2 a_pos;
attribute vec2 a_uv;
uniform vec2 u_res;
varying vec2 v_uv;
void main() {
  vec2 clip = (a_pos / u_res) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_uv = a_uv;
}
`;

const FRAG_SRC = `
precision mediump float;
uniform sampler2D u_tex;
uniform float u_shadowPass;
varying vec2 v_uv;
void main() {
  vec4 c = texture2D(u_tex, v_uv);
  if (u_shadowPass > 0.5) {
    gl_FragColor = vec4(0.04, 0.06, 0.10, c.a * 0.26);
  } else {
    gl_FragColor = c;
  }
}
`;

// 3x3 vertex grid -> 4 quads -> 8 triangles (24 indices)
const QUAD_INDICES = new Uint16Array([
  0, 1, 3, 1, 4, 3,
  1, 2, 4, 2, 5, 4,
  3, 4, 6, 4, 7, 6,
  4, 5, 7, 5, 8, 7,
]);

const GRID_UVS = new Float32Array([
  0.0, 0.0, 0.5, 0.0, 1.0, 0.0,
  0.0, 0.5, 0.5, 0.5, 1.0, 0.5,
  0.0, 1.0, 0.5, 1.0, 1.0, 1.0,
]);

interface LoadedTexture {
  tex: WebGLTexture;
  width: number;
  height: number;
}

/**
 * Hardware-accelerated WebGL 3x3 curved face-mesh AR try-on renderer.
 * Warps any transparent PNG/WebP wearable asset onto live MediaPipe landmarks with
 * 3D yaw/pitch protrusion parallax and a grounded contact drop shadow at 60 fps.
 */
export class WebGLOverlayRenderer {
  private gl: WebGLRenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private posBuf: WebGLBuffer | null = null;
  private uvBuf: WebGLBuffer | null = null;
  private idxBuf: WebGLBuffer | null = null;
  private textures = new Map<string, LoadedTexture>();
  private loading = new Set<string>();
  private locPos = -1;
  private locUv = -1;
  private locRes: WebGLUniformLocation | null = null;
  private locShadow: WebGLUniformLocation | null = null;

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl", {
      alpha: true,
      premultipliedAlpha: false,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) return;
    this.gl = gl;

    const vs = this.compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;

    this.program = prog;
    this.locPos = gl.getAttribLocation(prog, "a_pos");
    this.locUv = gl.getAttribLocation(prog, "a_uv");
    this.locRes = gl.getUniformLocation(prog, "u_res");
    this.locShadow = gl.getUniformLocation(prog, "u_shadowPass");

    this.posBuf = gl.createBuffer();
    this.uvBuf = gl.createBuffer();
    this.idxBuf = gl.createBuffer();

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, GRID_UVS, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, QUAD_INDICES, gl.STATIC_DRAW);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  private compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader | null {
    const s = gl.createShader(type);
    if (!s) return null;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      gl.deleteShader(s);
      return null;
    }
    return s;
  }

  ensureTexture(assetId: string, imageUrl: string): LoadedTexture | null {
    const existing = this.textures.get(assetId);
    if (existing) return existing;
    if (this.loading.has(assetId) || !this.gl) return null;

    this.loading.add(assetId);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      this.loading.delete(assetId);
      const gl = this.gl;
      if (!gl) return;
      const tex = gl.createTexture();
      if (!tex) return;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      this.textures.set(assetId, {
        tex,
        width: img.naturalWidth || 640,
        height: img.naturalHeight || 640,
      });
    };
    img.onerror = () => {
      this.loading.delete(assetId);
    };
    img.src = imageUrl;
    return null;
  }

  clear(width: number, height: number): void {
    const gl = this.gl;
    if (!gl) return;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  renderOverlay(
    analysis: LiveFaceAnalysis,
    asset: OverlayAssetSpec,
    canvasW: number,
    canvasH: number,
    wScale = 1.0,
    hScale = 1.0
  ): boolean {
    const gl = this.gl;
    if (!gl || !this.program || !this.posBuf || !this.uvBuf || !this.idxBuf) return false;
    const loaded = this.ensureTexture(asset.id, asset.imageUrl);
    if (!loaded) {
      this.clear(canvasW, canvasH);
      return false;
    }

    gl.viewport(0, 0, canvasW, canvasH);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const lm = analysis.landmarks;
    const fw = analysis.frameWidth;
    const fh = analysis.frameHeight;
    const coverScale = Math.max(canvasW / fw, canvasH / fh);
    const offsetX = (canvasW - fw * coverScale) / 2;
    const offsetY = (canvasH - fh * coverScale) / 2;

    const pt = (idx: number) => ({
      x: lm[idx].x * fw * coverScale + offsetX,
      y: lm[idx].y * fh * coverScale + offsetY,
    });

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
    const cheekMid = { x: (leftCheek.x + rightCheek.x) / 2, y: (leftCheek.y + rightCheek.y) / 2 };

    const faceWidthPx = Math.max(
      Math.hypot(rightCheek.x - leftCheek.x, rightCheek.y - leftCheek.y),
      80
    );
    const spec = asset.placement;

    const rollRad = (analysis.headPose.rollDeg * Math.PI) / 180;
    const ux = Math.cos(rollRad);
    const uy = Math.sin(rollRad);
    const vx = -uy;
    const vy = ux;

    const yawRad = (analysis.headPose.yawDeg * Math.PI) / 180;
    const pitchRad = (analysis.headPose.pitchDeg * Math.PI) / 180;

    const topAnchorPt =
      spec.topAnchor === "CROWN_ABOVE_FOREHEAD"
        ? forehead
        : spec.topAnchor === "GLABELLA"
          ? glabella
          : spec.topAnchor === "NASION_BRIDGE"
            ? nasion
            : spec.topAnchor === "NOSE_TIP"
              ? noseTip
              : { x: (leftAlare.x + rightAlare.x) / 2, y: (leftAlare.y + rightAlare.y) / 2 };

    const bottomAnchorPt =
      spec.bottomAnchor === "CHIN_PROMINENCE"
        ? chinProm
        : spec.bottomAnchor === "CHIN_DIP"
          ? chinDip
          : spec.bottomAnchor === "UPPER_LIP"
            ? upperLip
            : spec.bottomAnchor === "CHEEKBONE_LINE"
              ? cheekMid
              : subnasale;

    const rawTop = {
      x: topAnchorPt.x + vx * (spec.topOffsetFaceFrac * faceWidthPx),
      y: topAnchorPt.y + vy * (spec.topOffsetFaceFrac * faceWidthPx),
    };
    const rawBottom = {
      x: bottomAnchorPt.x + vx * (spec.bottomOffsetFaceFrac * faceWidthPx),
      y: bottomAnchorPt.y + vy * (spec.bottomOffsetFaceFrac * faceWidthPx),
    };

    const center = { x: (rawTop.x + rawBottom.x) / 2, y: (rawTop.y + rawBottom.y) / 2 };
    const targetSpanH = Math.max(
      Math.hypot(rawBottom.x - rawTop.x, rawBottom.y - rawTop.y),
      faceWidthPx * 0.25
    );

    const bmpAspect = loaded.width / Math.max(loaded.height, 1);
    const baseW = faceWidthPx * spec.widthFactorOfFace * wScale;
    const aspectH = baseW / bmpAspect;
    const isArch = Boolean(spec.isTopArch);
    const finalH = isArch
      ? (targetSpanH * 0.72 + aspectH * 0.28) * (0.65 + 0.35 * hScale)
      : (targetSpanH * 0.55 + aspectH * 0.45) * hScale;
    const finalW = isArch ? baseW * (0.8 + 0.2 * (finalH / Math.max(aspectH, 1))) : baseW;

    const halfW = finalW / 2;
    const halfH = finalH / 2;

    const sinYaw = Math.sin(yawRad);
    const sinPitch = Math.sin(pitchRad);
    const leftSideScale = Math.max(0.62, Math.min(1.24, 1 - sinYaw * 0.24));
    const rightSideScale = Math.max(0.62, Math.min(1.24, 1 + sinYaw * 0.24));
    const centerDepthX = sinYaw * faceWidthPx * spec.centerProtrusionFrac;
    const centerDepthY = -sinPitch * faceWidthPx * (spec.centerProtrusionFrac * 0.65);
    const cheekWrapBackY = faceWidthPx * 0.025;

    const verts = new Float32Array(18);
    const shadowVerts = new Float32Array(18);
    const shadowOffsetY = Math.max(3, Math.min(12, faceWidthPx * 0.022));
    const rowFrac = [-1, 0, 1];

    let idx = 0;
    for (let r = 0; r < 3; r++) {
      const rf = rowFrac[r];
      for (let c = 0; c < 3; c++) {
        const sideW = c === 0 ? -halfW * leftSideScale : c === 2 ? halfW * rightSideScale : 0;
        const cushionWeight = isArch && r === 0 ? 0.3 : isArch && r === 1 ? 0.55 : 1.0;
        const dx3d = c === 1 ? centerDepthX * cushionWeight : -centerDepthX * 0.18;
        const dy3d = c === 1 ? centerDepthY * cushionWeight : cheekWrapBackY * (r === 2 ? 0.5 : 1);

        const localY = rf * halfH;
        const px = center.x + ux * sideW + vx * localY + dx3d;
        const py = center.y + uy * sideW + vy * localY + dy3d;

        verts[idx] = px;
        verts[idx + 1] = py;
        shadowVerts[idx] = px;
        shadowVerts[idx + 1] = py + shadowOffsetY;
        idx += 2;
      }
    }

    gl.useProgram(this.program);
    gl.uniform2f(this.locRes, canvasW, canvasH);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, loaded.tex);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.enableVertexAttribArray(this.locUv);
    gl.vertexAttribPointer(this.locUv, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);

    // 1. Contact drop shadow pass
    gl.uniform1f(this.locShadow, 1.0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, shadowVerts, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.locPos);
    gl.vertexAttribPointer(this.locPos, 2, gl.FLOAT, false, 0, 0);
    gl.drawElements(gl.TRIANGLES, QUAD_INDICES.length, gl.UNSIGNED_SHORT, 0);

    // 2. Wearable overlay pass
    gl.uniform1f(this.locShadow, 0.0);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
    gl.drawElements(gl.TRIANGLES, QUAD_INDICES.length, gl.UNSIGNED_SHORT, 0);

    return true;
  }

  dispose(): void {
    const gl = this.gl;
    if (!gl) return;
    this.textures.forEach((t) => gl.deleteTexture(t.tex));
    this.textures.clear();
    if (this.posBuf) gl.deleteBuffer(this.posBuf);
    if (this.uvBuf) gl.deleteBuffer(this.uvBuf);
    if (this.idxBuf) gl.deleteBuffer(this.idxBuf);
    if (this.program) gl.deleteProgram(this.program);
    this.gl = null;
  }
}
