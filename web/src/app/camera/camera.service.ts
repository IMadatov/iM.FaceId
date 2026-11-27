import { Injectable, signal } from '@angular/core';

const MAX_CAPTURE_SIDE = 640;

/**
 * Owns the camera `MediaStream` and the frame-capture arithmetic.
 *
 * `start()` checks `isSecureContext()` before touching
 * `navigator.mediaDevices` — in an insecure context (plain HTTP on anything
 * other than `localhost`) that property can be `undefined`, so reading it
 * first throws an unhelpful `TypeError` instead of this service's
 * explanatory rejection. See docs/CLIENT_API.md and the spec's named
 * failure mode: "a silently dead camera" with no explanation is a failure
 * even if everything else works.
 *
 * Capture dimensions are computed once per `start()` call and reused for
 * every `captureFrame()` in that session — never recomputed per frame.
 * Task 9's two-frame challenge flow depends on both frames sharing exact
 * pixel dimensions; recomputing per frame (e.g. if the underlying video
 * element briefly reports a different size) would silently corrupt that
 * comparison.
 *
 * Holds no knowledge of the oval guide — that is the preview component's
 * concern.
 */
@Injectable({ providedIn: 'root' })
export class CameraService {
  private stream: MediaStream | null = null;
  private readonly video: HTMLVideoElement = document.createElement('video');
  private captureWidth = 0;
  private captureHeight = 0;

  private readonly trackSignal = signal<MediaStreamTrack | null>(null);

  get track(): MediaStreamTrack | null {
    return this.trackSignal();
  }

  isSecureContext(): boolean {
    return window.isSecureContext;
  }

  async start(): Promise<MediaStream> {
    if (!this.isSecureContext()) {
      throw new Error(
        'Camera access requires a secure context (HTTPS or localhost). ' +
          'This page was opened over plain HTTP from a non-localhost host, ' +
          'so the browser will not prompt for camera permission.',
      );
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        'Camera access is unavailable: navigator.mediaDevices.getUserMedia ' +
          'does not exist in this browser context.',
      );
    }

    // Release any previous session's tracks before starting a new one, so
    // a double start() without an intervening stop() cannot leave the
    // camera light on for a stream nothing still references.
    this.stop();

    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    this.stream = stream;
    this.trackSignal.set(stream.getVideoTracks()[0] ?? null);

    this.video.srcObject = stream;
    await this.video.play();

    const sourceWidth = this.video.videoWidth || 1;
    const sourceHeight = this.video.videoHeight || 1;
    const scale = Math.min(1, MAX_CAPTURE_SIDE / Math.max(sourceWidth, sourceHeight));
    this.captureWidth = Math.round(sourceWidth * scale);
    this.captureHeight = Math.round(sourceHeight * scale);

    return stream;
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.trackSignal.set(null);
    this.video.srcObject = null;
  }

  /**
   * Draws the current video frame onto an offscreen canvas at the
   * dimensions computed once in `start()`, and returns the full data URL
   * (prefix included) — never strip `data:image/jpeg;base64,` before
   * sending it on; the server accepts the data URL form as-is.
   */
  captureFrame(): string {
    const canvas = document.createElement('canvas');
    canvas.width = this.captureWidth;
    canvas.height = this.captureHeight;

    const ctx = canvas.getContext('2d');
    ctx?.drawImage(this.video, 0, 0, this.captureWidth, this.captureHeight);

    return canvas.toDataURL('image/jpeg', 0.92);
  }
}
