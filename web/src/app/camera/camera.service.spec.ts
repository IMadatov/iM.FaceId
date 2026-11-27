import { TestBed } from '@angular/core/testing';

import { CameraService } from './camera.service';

/**
 * jsdom implements neither getUserMedia nor real canvas rasterisation, so
 * every test here stubs at the boundary: `navigator.mediaDevices`,
 * `window.isSecureContext`, and the HTMLVideoElement/CanvasRenderingContext2D
 * surfaces the service touches. This proves the guard order, the dimension
 * arithmetic, and track cleanup against those stubs — it is not evidence
 * that a real camera capture works end to end (that is Task 12's job).
 */
describe('CameraService', () => {
  let service: CameraService;
  let secureContextValue: boolean;

  function setSecureContext(value: boolean): void {
    secureContextValue = value;
  }

  function stubVideoDimensions(width: number, height: number): void {
    Object.defineProperty(HTMLVideoElement.prototype, 'videoWidth', {
      configurable: true,
      get: () => width,
    });
    Object.defineProperty(HTMLVideoElement.prototype, 'videoHeight', {
      configurable: true,
      get: () => height,
    });
  }

  /**
   * Stubs frame size as 0x0 until `afterMs` has elapsed, then as
   * `width`x`height`. This is the real-camera case `play()` resolving does
   * not cover: playback has started but no frame has been decoded yet, so
   * the element legitimately still reports 0.
   */
  function stubDeferredVideoDimensions(width: number, height: number, afterMs: number): void {
    let ready = false;
    setTimeout(() => {
      ready = true;
    }, afterMs);
    Object.defineProperty(HTMLVideoElement.prototype, 'videoWidth', {
      configurable: true,
      get: () => (ready ? width : 0),
    });
    Object.defineProperty(HTMLVideoElement.prototype, 'videoHeight', {
      configurable: true,
      get: () => (ready ? height : 0),
    });
  }

  /**
   * Intercepts width/height on every canvas the service creates and records
   * the complete (width, height) pair. The service assigns width before
   * height, so recording on the height assignment is what captures a pair
   * with both values populated — recording on the width assignment would
   * read back a height of 0 and silently compare only widths.
   */
  function recordCanvasSizes(): Array<{ width: number; height: number }> {
    const sizes: Array<{ width: number; height: number }> = [];
    const originalCreateElement = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation((tagName: string, options?: unknown) => {
      const el = originalCreateElement(tagName, options as ElementCreationOptions);
      if (tagName === 'canvas') {
        const canvas = el as HTMLCanvasElement;
        let w = 0;
        let h = 0;
        Object.defineProperty(canvas, 'width', {
          configurable: true,
          get: () => w,
          set: (v: number) => {
            w = v;
          },
        });
        Object.defineProperty(canvas, 'height', {
          configurable: true,
          get: () => h,
          set: (v: number) => {
            h = v;
            sizes.push({ width: w, height: h });
          },
        });
      }
      return el;
    });
    return sizes;
  }

  function fakeTrack(): MediaStreamTrack {
    return { stop: vi.fn(), kind: 'video' } as unknown as MediaStreamTrack;
  }

  function fakeStream(tracks: MediaStreamTrack[]): MediaStream {
    return {
      getTracks: () => tracks,
      getVideoTracks: () => tracks.filter((t) => t.kind === 'video'),
    } as unknown as MediaStream;
  }

  beforeEach(() => {
    TestBed.configureTestingModule({});
    service = TestBed.inject(CameraService);

    secureContextValue = true;
    Object.defineProperty(window, 'isSecureContext', {
      configurable: true,
      get: () => secureContextValue,
    });

    // jsdom's canvas has no real 2D context; stub just enough for the
    // service's draw-and-encode path.
    HTMLCanvasElement.prototype.getContext = vi.fn().mockReturnValue({
      drawImage: vi.fn(),
    }) as unknown as typeof HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.toDataURL = vi
      .fn()
      .mockImplementation(() => `data:image/jpeg;base64,stub-${Math.random()}`);

    // jsdom's HTMLMediaElement has no real play(); the service calls it
    // as part of wiring the stream to its internal offscreen video.
    HTMLMediaElement.prototype.play = vi.fn().mockResolvedValue(undefined);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('reports an insecure context when window.isSecureContext is false', () => {
    setSecureContext(false);

    expect(service.isSecureContext()).toBe(false);
  });

  it('reports a secure context when window.isSecureContext is true', () => {
    setSecureContext(true);

    expect(service.isSecureContext()).toBe(true);
  });

  it('does not call getUserMedia in an insecure context', async () => {
    setSecureContext(false);
    const getUserMedia = vi.fn();
    // Insecure contexts may leave navigator.mediaDevices undefined entirely;
    // the service must never read it before the secure-context check.
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: undefined,
    });

    await expect(service.start()).rejects.toThrow(/https|localhost/i);
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  it('downscales a captured frame so its longest side is at most 640', async () => {
    setSecureContext(true);
    stubVideoDimensions(3840, 2160);
    const stream = fakeStream([fakeTrack()]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    const sizes = recordCanvasSizes();

    await service.start();
    service.captureFrame();

    expect(sizes).toEqual([{ width: 640, height: 360 }]);
  });

  it('leaves an already-small frame alone rather than upscaling', async () => {
    setSecureContext(true);
    stubVideoDimensions(320, 240);
    const stream = fakeStream([fakeTrack()]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    const sizes = recordCanvasSizes();

    await service.start();
    service.captureFrame();

    expect(sizes).toEqual([{ width: 320, height: 240 }]);
  });

  it('produces a data URL under 5 MB decoded for a 4K source', async () => {
    setSecureContext(true);
    stubVideoDimensions(3840, 2160);
    const stream = fakeStream([fakeTrack()]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    await service.start();
    const dataUrl = service.captureFrame();

    expect(dataUrl.startsWith('data:image/jpeg;base64,')).toBe(true);
    const base64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
    // Decoded size is ~3/4 of the base64 string length.
    const decodedBytes = Math.ceil((base64.length * 3) / 4);
    expect(decodedBytes).toBeLessThan(5_000_000);
  });

  it('captures successive frames at identical dimensions from one started track', async () => {
    setSecureContext(true);
    stubVideoDimensions(1080, 1920); // portrait source
    const stream = fakeStream([fakeTrack()]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    const sizes = recordCanvasSizes();

    await service.start();
    service.captureFrame();
    // Simulate the video source changing dimensions mid-session (e.g. the
    // camera driver renegotiating). Capture dimensions must still be the
    // ones computed at start(), not recomputed per frame.
    stubVideoDimensions(3840, 2160);
    service.captureFrame();

    expect(sizes.length).toBe(2);
    expect(sizes[0]).toEqual(sizes[1]);
    // Pin the actual value too, so this cannot pass by both frames being
    // equally wrong (e.g. both 1x1, or both recomputed to the new size).
    expect(sizes[0]).toEqual({ width: 360, height: 640 });
  });

  it('exposes the active track after start()', async () => {
    setSecureContext(true);
    stubVideoDimensions(640, 480);
    const track = fakeTrack();
    const stream = fakeStream([track]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    expect(service.track).toBeNull();
    await service.start();

    expect(service.track).toBe(track);
  });

  it('stop() releases every track', async () => {
    setSecureContext(true);
    stubVideoDimensions(640, 480);
    const trackA = fakeTrack();
    const trackB = fakeTrack();
    const stream = fakeStream([trackA, trackB]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    await service.start();
    service.stop();

    expect(trackA.stop).toHaveBeenCalledTimes(1);
    expect(trackB.stop).toHaveBeenCalledTimes(1);
    expect(service.track).toBeNull();
  });

  it('is safe to stop() when never started', () => {
    expect(() => service.stop()).not.toThrow();
  });

  it('is safe to stop() twice in a row', async () => {
    setSecureContext(true);
    stubVideoDimensions(640, 480);
    const track = fakeTrack();
    const stream = fakeStream([track]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    await service.start();
    service.stop();

    expect(() => service.stop()).not.toThrow();
    expect(track.stop).toHaveBeenCalledTimes(1);
  });

  it('stops the previous stream when start() is called again without an intervening stop()', async () => {
    setSecureContext(true);
    stubVideoDimensions(640, 480);
    const trackA = fakeTrack();
    const trackB = fakeTrack();
    const getUserMedia = vi
      .fn()
      .mockResolvedValueOnce(fakeStream([trackA]))
      .mockResolvedValueOnce(fakeStream([trackB]));
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia },
    });

    await service.start();
    await service.start();

    expect(trackA.stop).toHaveBeenCalledTimes(1);
    expect(service.track).toBe(trackB);

    service.stop();
    expect(trackB.stop).toHaveBeenCalledTimes(1);
  });

  it('waits for a real frame size when the video reports 0x0 at play() resolution', async () => {
    setSecureContext(true);
    // play() resolves when playback starts, not when the first frame is
    // decoded, so the element reports 0x0 for the first ~120 ms here.
    stubDeferredVideoDimensions(3840, 2160, 120);
    const stream = fakeStream([fakeTrack()]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    const sizes = recordCanvasSizes();

    await service.start();
    service.captureFrame();

    // The session must be scaled from the real 3840x2160, not pinned to
    // 1x1 by a sentinel fallback reading the transient 0.
    expect(sizes).toEqual([{ width: 640, height: 360 }]);
  });

  it('rejects rather than capturing 1x1 when the video never reports a frame size', async () => {
    setSecureContext(true);
    stubVideoDimensions(0, 0);
    const track = fakeTrack();
    const stream = fakeStream([track]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    vi.useFakeTimers();
    try {
      const pending = service.start();
      // Attach the rejection assertion before advancing, so the rejection
      // is never momentarily unhandled.
      const assertion = expect(pending).rejects.toThrow(/never reported a frame size/i);
      await vi.advanceTimersByTimeAsync(4000);
      await assertion;
    } finally {
      vi.useRealTimers();
    }

    // The camera must not be left held open by a start() that failed.
    expect(track.stop).toHaveBeenCalledTimes(1);
    expect(service.track).toBeNull();
  });
});
