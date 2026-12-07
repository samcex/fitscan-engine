import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { Point3D } from "./types.js";

export interface TrackerOptions {
  /** Base URL serving MediaPipe WASM files (self-host for strict GDPR/revDSG compliance). */
  wasmBaseUrl?: string;
  /** URL to face_landmarker.task model asset. */
  modelAssetPath?: string;
  minFaceDetectionConfidence?: number;
  minFacePresenceConfidence?: number;
  minTrackingConfidence?: number;
}

const DEFAULT_WASM_BASE_URL = "/wasm";
const DEFAULT_MODEL_ASSET_PATH = "/models/face_landmarker.task";

/**
 * 100% on-device MediaPipe 478-point Face Landmarker wrapper with automatic GPU -> CPU fallback.
 * Zero video frames or facial images are ever transmitted over the network.
 */
export class OnDeviceFaceTracker {
  private videoPromise: Promise<FaceLandmarker> | null = null;
  private imagePromise: Promise<FaceLandmarker> | null = null;
  private readonly opts: Required<TrackerOptions>;

  constructor(options: TrackerOptions = {}) {
    this.opts = {
      wasmBaseUrl: options.wasmBaseUrl ?? DEFAULT_WASM_BASE_URL,
      modelAssetPath: options.modelAssetPath ?? DEFAULT_MODEL_ASSET_PATH,
      minFaceDetectionConfidence: options.minFaceDetectionConfidence ?? 0.55,
      minFacePresenceConfidence: options.minFacePresenceConfidence ?? 0.55,
      minTrackingConfidence: options.minTrackingConfidence ?? 0.55,
    };
  }

  private async createLandmarker(runningMode: "VIDEO" | "IMAGE"): Promise<FaceLandmarker> {
    const vision = await FilesetResolver.forVisionTasks(this.opts.wasmBaseUrl);
    const shared = {
      runningMode,
      numFaces: 1,
      minFaceDetectionConfidence: this.opts.minFaceDetectionConfidence,
      minFacePresenceConfidence: this.opts.minFacePresenceConfidence,
      minTrackingConfidence: this.opts.minTrackingConfidence,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    };
    try {
      return await FaceLandmarker.createFromOptions(vision, {
        ...shared,
        baseOptions: {
          modelAssetPath: this.opts.modelAssetPath,
          delegate: "GPU",
        },
      });
    } catch {
      return await FaceLandmarker.createFromOptions(vision, {
        ...shared,
        baseOptions: {
          modelAssetPath: this.opts.modelAssetPath,
          delegate: "CPU",
        },
      });
    }
  }

  getVideoLandmarker(): Promise<FaceLandmarker> {
    if (!this.videoPromise) {
      this.videoPromise = this.createLandmarker("VIDEO").catch((err) => {
        this.videoPromise = null;
        throw err;
      });
    }
    return this.videoPromise;
  }

  getImageLandmarker(): Promise<FaceLandmarker> {
    if (!this.imagePromise) {
      this.imagePromise = this.createLandmarker("IMAGE").catch((err) => {
        this.imagePromise = null;
        throw err;
      });
    }
    return this.imagePromise;
  }

  detectVideoLandmarks(
    landmarker: FaceLandmarker,
    video: HTMLVideoElement,
    timestampMs: number,
    mirrorX = true
  ): Point3D[] | null {
    if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) return null;
    const result = landmarker.detectForVideo(video, timestampMs);
    const first = result.faceLandmarks?.[0];
    if (!first || first.length === 0) return null;
    return first.map((p) => ({
      x: mirrorX ? 1 - p.x : p.x,
      y: p.y,
      z: p.z,
    }));
  }

  async detectImageLandmarks(
    source: HTMLImageElement | HTMLCanvasElement | ImageBitmap
  ): Promise<{ landmarks: Point3D[]; width: number; height: number } | null> {
    const landmarker = await this.getImageLandmarker();
    const result = landmarker.detect(source);
    const first = result.faceLandmarks?.[0];
    if (!first || first.length === 0) return null;
    const width = "naturalWidth" in source ? source.naturalWidth || source.width : source.width;
    const height = "naturalHeight" in source ? source.naturalHeight || source.height : source.height;
    return {
      landmarks: first.map((p) => ({ x: p.x, y: p.y, z: p.z })),
      width,
      height,
    };
  }
}
