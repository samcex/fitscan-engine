import { LiveFaceAnalysis, OverlayAssetSpec, OverlayPlacementSpec } from "./types.js";
import { LM } from "./landmarks.js";
import { PoseSmoother, PoseSmootherOptions } from "./smoother.js";
import {
  buildGridTopology,
  computeRealisticOverlayMesh,
  LightingEstimate,
  MESH_COLS,
  MESH_ROWS,
  SmoothedPoseOverride,
} from "./realisticFitMesh.js";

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

export interface WebGLOverlayRendererOptions {
  /** Enable One-Euro pose & anchor smoothing for jitter-free 60fps AR try-on. Default: false */
  enableSmoothing?: boolean;
  /** Optional tuning parameters for the internal PoseSmoother. */
  smootherOptions?: PoseSmootherOptions;
  /** Default overlay opacity in [0, 1]. Default: 1.0 */
  opacity?: number;
}

/** Optional per-frame photorealistic rendering overrides for `renderOverlay()`. */
export interface OverlayRenderOptions {
  /** Real-world product width in mm for exact 1:1 physical scaling (when `analysis.mmPerPx > 0`). */
  physicalWidthMm?: number;
  /** Enable cheek/head silhouette occlusion on yaw turns (default true). */
  enableHeadOcclusion?: boolean;
  /** Ambient room-light tint, brightness, specular sheen, and contact shadow tuning. */
  lighting?: LightingEstimate;
  /** Per-frame opacity override in [0, 1]. */
  opacity?: number;
}

const VERT_SRC = `
attribute vec2 a_pos;
attribute vec2 a_uv;
attribute float a_occ;
attribute float a_curve;
uniform vec2 u_res;
varying vec2 v_uv;
varying float v_occ;
varying float v_curve;
void main() {
  vec2 clip = (a_pos / u_res) * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_uv = a_uv;
  v_occ = a_occ;
  v_curve = a_curve;
}
`;

const FRAG_SRC = `
precision mediump float;
uniform sampler2D u_tex;
uniform float u_shadowPass;
uniform float u_opacity;
uniform vec3 u_ambientTint;
uniform float u_specular;
uniform float u_shadowStrength;
varying vec2 v_uv;
varying float v_occ;
varying float v_curve;
void main() {
  vec4 c = texture2D(u_tex, v_uv);
  float occ = clamp(v_occ, 0.0, 1.0);
  if (u_shadowPass > 0.5) {
    gl_FragColor = vec4(0.04, 0.06, 0.10, c.a * u_shadowStrength * u_opacity * occ);
  } else {
    float edgeShade = 0.92 + 0.08 * (1.0 - v_curve * v_curve);
    vec3 lit = c.rgb * u_ambientTint * edgeShade;
    float highlight = pow(max(0.0, 1.0 - abs(v_curve - 0.18)), 5.0) * u_specular;
    float rim = pow(abs(v_curve), 3.0) * (u_specular * 0.35);
    vec3 finalRgb = clamp(lit + vec3(highlight + rim) * u_ambientTint, 0.0, 1.0);
    gl_FragColor = vec4(finalRgb, c.a * u_opacity * occ);
  }
}
`;

// 12x10 curved vertex grid -> 143 vertices -> 240 triangles (720 indices)
const MESH_TOPOLOGY = buildGridTopology(MESH_COLS, MESH_ROWS);

interface LoadedTexture {
  tex: WebGLTexture;
  width: number;
  height: number;
}

const clampOpacity = (v: number): number =>
  Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 1.0;

const clampNum = (v: number, lo: number, hi: number, fallback: number): number =>
  Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : fallback;

/**
 * Hardware-accelerated WebGL 12x10 (143-vertex) curved face-mesh AR try-on renderer.
 * Warps any transparent PNG/WebP wearable asset onto live MediaPipe landmarks with
 * cylindrical 3D curvature, 1:1 physical millimeter sizing, yaw/pitch protrusion parallax,
 * cheek/head silhouette occlusion, ambient/specular lighting, optional 1€ pose smoothing,
 * context-loss recovery, and a grounded contact drop shadow at 60 fps.
 */
export class WebGLOverlayRenderer {
  private readonly canvas: HTMLCanvasElement;
  private gl: WebGLRenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private posBuf: WebGLBuffer | null = null;
  private uvBuf: WebGLBuffer | null = null;
  private occBuf: WebGLBuffer | null = null;
  private curveBuf: WebGLBuffer | null = null;
  private idxBuf: WebGLBuffer | null = null;
  private textures = new Map<string, LoadedTexture>();
  private loading = new Set<string>();
  private locPos = -1;
  private locUv = -1;
  private locOcc = -1;
  private locCurve = -1;
  private locRes: WebGLUniformLocation | null = null;
  private locShadow: WebGLUniformLocation | null = null;
  private locOpacity: WebGLUniformLocation | null = null;
  private locAmbientTint: WebGLUniformLocation | null = null;
  private locSpecular: WebGLUniformLocation | null = null;
  private locShadowStrength: WebGLUniformLocation | null = null;

  private contextLost = false;
  private opacity: number;
  private readonly poseSmoother: PoseSmoother | null;

  private readonly handleContextLost = (event: Event): void => {
    event.preventDefault();
    this.contextLost = true;
    this.textures.clear();
    this.loading.clear();
    this.program = null;
    this.posBuf = null;
    this.uvBuf = null;
    this.occBuf = null;
    this.curveBuf = null;
    this.idxBuf = null;
  };

  private readonly handleContextRestored = (): void => {
    this.contextLost = false;
    this.initGL();
  };

  constructor(canvas: HTMLCanvasElement, options: WebGLOverlayRendererOptions = {}) {
    this.canvas = canvas;
    this.opacity = clampOpacity(options.opacity ?? 1.0);
    this.poseSmoother = options.enableSmoothing
      ? new PoseSmoother(options.smootherOptions)
      : null;

    this.canvas.addEventListener("webglcontextlost", this.handleContextLost, false);
    this.canvas.addEventListener("webglcontextrestored", this.handleContextRestored, false);

    this.initGL();
  }

  private initGL(): void {
    const gl = this.canvas.getContext("webgl", {
      alpha: true,
      premultipliedAlpha: false,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      this.gl = null;
      return;
    }
    this.gl = gl;

    const vs = this.compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return;
    }

    this.program = prog;
    this.locPos = gl.getAttribLocation(prog, "a_pos");
    this.locUv = gl.getAttribLocation(prog, "a_uv");
    this.locOcc = gl.getAttribLocation(prog, "a_occ");
    this.locCurve = gl.getAttribLocation(prog, "a_curve");
    this.locRes = gl.getUniformLocation(prog, "u_res");
    this.locShadow = gl.getUniformLocation(prog, "u_shadowPass");
    this.locOpacity = gl.getUniformLocation(prog, "u_opacity");
    this.locAmbientTint = gl.getUniformLocation(prog, "u_ambientTint");
    this.locSpecular = gl.getUniformLocation(prog, "u_specular");
    this.locShadowStrength = gl.getUniformLocation(prog, "u_shadowStrength");

    this.posBuf = gl.createBuffer();
    this.uvBuf = gl.createBuffer();
    this.occBuf = gl.createBuffer();
    this.curveBuf = gl.createBuffer();
    this.idxBuf = gl.createBuffer();

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, MESH_TOPOLOGY.uvs, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, MESH_TOPOLOGY.indices, gl.STATIC_DRAW);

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

  /** Sets the default overlay opacity (0..1). */
  setOpacity(opacity: number): void {
    this.opacity = clampOpacity(opacity);
  }

  /** Resets the internal One-Euro pose smoother (e.g. when switching faces or assets). */
  resetSmoothing(): void {
    this.poseSmoother?.reset();
  }

  /** Returns true when the WebGL context is currently lost. */
  isContextLost(): boolean {
    return this.contextLost || (this.gl?.isContextLost() ?? false);
  }

  ensureTexture(assetId: string, imageUrl: string): LoadedTexture | null {
    if (this.contextLost) return null;
    const existing = this.textures.get(assetId);
    if (existing) return existing;
    if (this.loading.has(assetId) || !this.gl) return null;

    this.loading.add(assetId);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      this.loading.delete(assetId);
      const gl = this.gl;
      if (!gl || this.contextLost || gl.isContextLost()) return;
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
    if (!gl || this.contextLost || gl.isContextLost()) return;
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
    hScale = 1.0,
    opacity?: number,
    renderOpts?: OverlayRenderOptions
  ): boolean {
    const gl = this.gl;
    if (
      !gl ||
      this.contextLost ||
      gl.isContextLost() ||
      !this.program ||
      !this.posBuf ||
      !this.uvBuf ||
      !this.occBuf ||
      !this.curveBuf ||
      !this.idxBuf
    ) {
      return false;
    }
    const loaded = this.ensureTexture(asset.id, asset.imageUrl);
    if (!loaded) {
      this.clear(canvasW, canvasH);
      return false;
    }

    gl.viewport(0, 0, canvasW, canvasH);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    let smoothedPose: SmoothedPoseOverride | undefined;
    if (this.poseSmoother) {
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
      const cheekMid = {
        x: (leftCheek.x + rightCheek.x) / 2,
        y: (leftCheek.y + rightCheek.y) / 2,
      };
      const leftAlare = pt(LM.LEFT_ALARE);
      const rightAlare = pt(LM.RIGHT_ALARE);
      const spec = asset.placement;

      const topAnchorPt =
        spec.topAnchor === "CROWN_ABOVE_FOREHEAD"
          ? pt(LM.FOREHEAD_TOP)
          : spec.topAnchor === "GLABELLA"
            ? pt(LM.GLABELLA)
            : spec.topAnchor === "NASION_BRIDGE"
              ? pt(LM.NASION_BRIDGE)
              : spec.topAnchor === "NOSE_TIP"
                ? pt(LM.NOSE_TIP)
                : { x: (leftAlare.x + rightAlare.x) / 2, y: (leftAlare.y + rightAlare.y) / 2 };

      const bottomAnchorPt =
        spec.bottomAnchor === "CHIN_PROMINENCE"
          ? pt(LM.CHIN_PROMINENCE)
          : spec.bottomAnchor === "CHIN_DIP"
            ? pt(LM.MENTOLABIAL_DIP)
            : spec.bottomAnchor === "UPPER_LIP"
              ? pt(LM.UPPER_LIP_TOP)
              : spec.bottomAnchor === "CHEEKBONE_LINE"
                ? cheekMid
                : pt(LM.SUBNASALE);

      const nowMs =
        typeof performance !== "undefined" && typeof performance.now === "function"
          ? performance.now()
          : Date.now();
      const smoothed = this.poseSmoother.smooth(
        {
          yawDeg: analysis.headPose.yawDeg,
          pitchDeg: analysis.headPose.pitchDeg,
          rollDeg: analysis.headPose.rollDeg,
          mmPerPx: analysis.mmPerPx,
          anchors2D: {
            leftCheek,
            rightCheek,
            topAnchor: topAnchorPt,
            bottomAnchor: bottomAnchorPt,
          },
        },
        nowMs
      );
      smoothedPose = {
        yawDeg: smoothed.yawDeg,
        pitchDeg: smoothed.pitchDeg,
        rollDeg: smoothed.rollDeg,
        leftCheek: smoothed.anchors2D?.leftCheek,
        rightCheek: smoothed.anchors2D?.rightCheek,
        topAnchor: smoothed.anchors2D?.topAnchor,
        bottomAnchor: smoothed.anchors2D?.bottomAnchor,
      };
    }

    const bmpAspect = loaded.width / Math.max(loaded.height, 1);
    const mesh = computeRealisticOverlayMesh(
      analysis,
      asset.placement,
      canvasW,
      canvasH,
      bmpAspect,
      {
        wScale,
        hScale,
        physicalWidthMm: renderOpts?.physicalWidthMm,
        enableHeadOcclusion: renderOpts?.enableHeadOcclusion,
        smoothedPose,
      }
    );

    const effectiveOpacity = clampOpacity(
      renderOpts?.opacity !== undefined
        ? renderOpts.opacity
        : opacity !== undefined
          ? opacity
          : this.opacity
    );

    const lighting = renderOpts?.lighting;
    const brightness = clampNum(lighting?.brightness ?? 1.0, 0.25, 2.0, 1.0);
    const ambR = clampNum(lighting?.ambientRgb?.[0] ?? 1.0, 0.2, 2.0, 1.0) * brightness;
    const ambG = clampNum(lighting?.ambientRgb?.[1] ?? 1.0, 0.2, 2.0, 1.0) * brightness;
    const ambB = clampNum(lighting?.ambientRgb?.[2] ?? 1.0, 0.2, 2.0, 1.0) * brightness;
    const specular = clampNum(lighting?.specularStrength ?? 0.14, 0.0, 1.0, 0.14);
    const shadowStrength = clampNum(lighting?.shadowStrength ?? 0.26, 0.0, 1.0, 0.26);

    gl.useProgram(this.program);
    gl.uniform2f(this.locRes, canvasW, canvasH);
    gl.uniform1f(this.locOpacity, effectiveOpacity);
    gl.uniform3f(this.locAmbientTint, ambR, ambG, ambB);
    gl.uniform1f(this.locSpecular, specular);
    gl.uniform1f(this.locShadowStrength, shadowStrength);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, loaded.tex);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.enableVertexAttribArray(this.locUv);
    gl.vertexAttribPointer(this.locUv, 2, gl.FLOAT, false, 0, 0);

    if (this.locOcc >= 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.occBuf);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.occlusionAlphas, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.locOcc);
      gl.vertexAttribPointer(this.locOcc, 1, gl.FLOAT, false, 0, 0);
    }

    if (this.locCurve >= 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.curveBuf);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.curvatureNormals, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.locCurve);
      gl.vertexAttribPointer(this.locCurve, 1, gl.FLOAT, false, 0, 0);
    }

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);

    // 1. Contact drop shadow pass
    gl.uniform1f(this.locShadow, 1.0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.shadowPositions, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.locPos);
    gl.vertexAttribPointer(this.locPos, 2, gl.FLOAT, false, 0, 0);
    gl.drawElements(gl.TRIANGLES, MESH_TOPOLOGY.indices.length, gl.UNSIGNED_SHORT, 0);

    // 2. Wearable overlay pass
    gl.uniform1f(this.locShadow, 0.0);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.DYNAMIC_DRAW);
    gl.drawElements(gl.TRIANGLES, MESH_TOPOLOGY.indices.length, gl.UNSIGNED_SHORT, 0);

    return true;
  }

  dispose(): void {
    this.canvas.removeEventListener("webglcontextlost", this.handleContextLost, false);
    this.canvas.removeEventListener("webglcontextrestored", this.handleContextRestored, false);
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      this.textures.forEach((t) => gl.deleteTexture(t.tex));
      if (this.posBuf) gl.deleteBuffer(this.posBuf);
      if (this.uvBuf) gl.deleteBuffer(this.uvBuf);
      if (this.occBuf) gl.deleteBuffer(this.occBuf);
      if (this.curveBuf) gl.deleteBuffer(this.curveBuf);
      if (this.idxBuf) gl.deleteBuffer(this.idxBuf);
      if (this.program) gl.deleteProgram(this.program);
    }
    this.textures.clear();
    this.loading.clear();
    this.posBuf = null;
    this.uvBuf = null;
    this.occBuf = null;
    this.curveBuf = null;
    this.idxBuf = null;
    this.program = null;
    this.gl = null;
  }
}
