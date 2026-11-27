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

    let capturedWidth = 0;
    let capturedHeight = 0;
    const originalCreateElement = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation((tagName: string, options?: unknown) => {
      const el = originalCreateElement(tagName, options as ElementCreationOptions);
      if (tagName === 'canvas') {
        const canvas = el as HTMLCanvasElement;
        Object.defineProperty(canvas, 'width', {
          configurable: true,
          get: () => capturedWidth,
          set: (v: number) => {
            capturedWidth = v;
          },
        });
        Object.defineProperty(canvas, 'height', {
          configurable: true,
          get: () => capturedHeight,
          set: (v: number) => {
            capturedHeight = v;
          },
        });
      }
      return el;
    });

    await service.start();
    service.captureFrame();

    expect(Math.max(capturedWidth, capturedHeight)).toBe(640);
    expect(capturedWidth).toBeGreaterThan(0);
    expect(capturedHeight).toBeGreaterThan(0);
    expect(capturedWidth).toBeLessThanOrEqual(640);
    expect(capturedHeight).toBeLessThanOrEqual(640);
  });

  it('leaves an already-small frame alone rather than upscaling', async () => {
    setSecureContext(true);
    stubVideoDimensions(320, 240);
    const stream = fakeStream([fakeTrack()]);
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(stream) },
    });

    let capturedWidth = 0;
    let capturedHeight = 0;
    const originalCreateElement = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation((tagName: string, options?: unknown) => {
      const el = originalCreateElement(tagName, options as ElementCreationOptions);
      if (tagName === 'canvas') {
        const canvas = el as HTMLCanvasElement;
        Object.defineProperty(canvas, 'width', {
          configurable: true,
          get: () => capturedWidth,
          set: (v: number) => {
            capturedWidth = v;
          },
        });
        Object.defineProperty(canvas, 'height', {
          configurable: true,
          get: () => capturedHeight,
          set: (v: number) => {
            capturedHeight = v;
          },
        });
      }
      return el;
    });

    await service.start();
    service.captureFrame();

    expect(capturedWidth).toBe(320);
    expect(capturedHeight).toBe(240);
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
            sizes.push({ width: w, height: h });
          },
        });
        Object.defineProperty(canvas, 'height', {
          configurable: true,
          get: () => h,
          set: (v: number) => {
            h = v;
          },
        });
      }
      return el;
    });

    await service.start();
    service.captureFrame();
    // Simulate the video source changing dimensions mid-session (e.g. the
    // camera driver renegotiating). Capture dimensions must still be the
    // ones computed at start(), not recomputed per frame.
    stubVideoDimensions(3840, 2160);
    service.captureFrame();

    expect(sizes.length).toBe(2);
    expect(sizes[0]).toEqual(sizes[1]);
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
});
