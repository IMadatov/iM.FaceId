import { Injectable, signal } from '@angular/core';

const MAX_CAPTURE_SIDE = 640;

/**
 * How long `start()` waits for the video element to report a real frame
 * size before giving up. `play()` resolves when playback *starts*, not when
 * the first frame is decoded, so `videoWidth`/`videoHeight` can still be 0
 * at that moment on a slow-starting camera. Short enough that a genuinely
 * absent or blocked camera fails fast.
 */
const DIMENSION_WAIT_TIMEOUT_MS = 3000;
const DIMENSION_WAIT_POLL_MS = 50;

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
 * Because those dimensions are computed once and bind the whole session,
 * `start()` waits for the video element to report a genuinely non-zero
 * frame size before computing them, and throws if it never does. There is
 * deliberately no sentinel fallback: a `|| 1` here would not degrade a
 * single frame, it would pin every frame of the session to 1x1, which
 * renders a normal-looking preview while every capture is a one-pixel
 * image the server then rejects with a `min_side` error pointing nowhere
 * near the real cause. A loud failure is correct; a silent 1x1 session is
 * the spec's named anti-goal in its corrupted-rather-than-dead form.
 *
 * Holds no knowledge of the oval guide — that is the preview component's
 * concern.
 */
@Injectable({ providedIn: 'root' })
export class CameraService {
  private stream: MediaStream | null = null;
  private readonly video: HTMLVideoElement = CameraService.createCaptureVideo();
  private captureWidth = 0;
  private captureHeight = 0;

  /**
   * The offscreen element frames are drawn from. It is never attached to
   * the document — the preview component renders its own `<video>` for
   * display. `muted` and `playsInline` are both set because a detached,
   * unmuted video element is the configuration browsers are most free to
   * deprioritise for decode scheduling, and Safari will not play inline
   * without `playsInline`. Neither has a downside on a capture-only
   * element.
   */
  private static createCaptureVideo(): HTMLVideoElement {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    return video;
  }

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

    try {
      await this.waitForFrameSize();
    } catch (err) {
      // Release the camera we just acquired: the caller got a rejection
      // and has no reason to expect it still holds the device.
      this.stop();
      throw err;
    }

    const sourceWidth = this.video.videoWidth;
    const sourceHeight = this.video.videoHeight;
    const scale = Math.min(1, MAX_CAPTURE_SIDE / Math.max(sourceWidth, sourceHeight));
    this.captureWidth = Math.round(sourceWidth * scale);
    this.captureHeight = Math.round(sourceHeight * scale);

    return stream;
  }

  /**
   * Resolves once the video element reports a non-zero frame size, or
   * throws once `DIMENSION_WAIT_TIMEOUT_MS` has elapsed. Polling rather
   * than waiting on `loadedmetadata` alone: dimensions can populate later
   * than that event fires, so the event is a latency optimisation at best
   * and a missed wake-up at worst, whereas re-reading the property is
   * authoritative every time.
   */
  private async waitForFrameSize(): Promise<void> {
    const deadline = Date.now() + DIMENSION_WAIT_TIMEOUT_MS;

    while (this.video.videoWidth === 0 || this.video.videoHeight === 0) {
      if (Date.now() >= deadline) {
        throw new Error(
          'The camera started but never reported a frame size within ' +
            `${DIMENSION_WAIT_TIMEOUT_MS} ms (videoWidth/videoHeight ` +
            'stayed 0), so no frame can be captured. The device may be ' +
            'held by another application or blocked by the operating ' +
            'system. The camera has been released; try starting again.',
        );
      }
      await new Promise<void>((resolve) => setTimeout(resolve, DIMENSION_WAIT_POLL_MS));
    }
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
