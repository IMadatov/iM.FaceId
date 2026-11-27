import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { LivenessComponent } from './liveness.component';

describe('LivenessComponent', () => {
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [LivenessComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('prompts an explicit head turn, naming the direction per frame', () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    // Frame 0: straight. Frame 1: right. Frame 2: left. Frame 3: straight
    // again. If the prompts were reduced to generic "hold still" or "move"
    // copy, these assertions on the named directions would fail.
    component.frames.set([]);
    expect(component['currentPrompt']()).toMatch(/straight/i);

    component.frames.set(['frame-0']);
    expect(component['currentPrompt']()).toMatch(/right/i);

    component.frames.set(['frame-0', 'frame-1']);
    expect(component['currentPrompt']()).toMatch(/left/i);

    component.frames.set(['frame-0', 'frame-1', 'frame-2']);
    expect(component['currentPrompt']()).toMatch(/straight/i);

    // Guard against a prompt sequence that never actually mentions a turn
    // at all (e.g. all four prompts collapsed to "hold still").
    const allPrompts = [0, 1, 2, 3].map((i) => {
      component.frames.set(Array.from({ length: i }, (_, j) => `frame-${j}`));
      return component['currentPrompt']();
    });
    expect(allPrompts.some((p) => /right/i.test(p))).toBe(true);
    expect(allPrompts.some((p) => /left/i.test(p))).toBe(true);
  });

  it('caps the frame count at 5 and refuses to submit fewer than 2', () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    expect(component.maxFrames).toBe(5);
    expect(component.minFrames).toBe(2);

    // Below the minimum: submit() must not issue a request at all.
    component.frames.set(['only-one-frame']);
    component.submit();
    httpMock.expectNone('/v1/faces/liveness');

    // At the cap: captureFromCamera must not push past 5, even if called
    // again (e.g. a user double-clicking "Capture frame").
    component.frames.set(['f0', 'f1', 'f2', 'f3', 'f4']);
    const captureSpy = vi.spyOn(component.camera, 'captureFrame');
    component.captureFromCamera();
    expect(component.frames().length).toBe(5);
    expect(captureSpy).not.toHaveBeenCalled();
  });

  it('sends liveness_min_planarity and liveness_min_view_change as null when untouched', () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.frames.set(['f0', 'f1']);
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness');
    expect(req.request.method).toBe('POST');
    expect(req.request.body.liveness_min_planarity).toBeNull();
    expect('liveness_min_planarity' in req.request.body).toBe(true);
    expect(req.request.body.liveness_min_view_change).toBeNull();
    expect('liveness_min_view_change' in req.request.body).toBe(true);
    expect(req.request.body.liveness_min_distance).toBeNull();
    expect('liveness_min_distance' in req.request.body).toBe(true);
    // match_threshold must never reach this request body: the shared
    // overrides model always carries the key, but FaceLivenessRequest has
    // no such field and the server forbids unexpected keys.
    expect('match_threshold' in req.request.body).toBe(false);

    req.flush({
      ok: true,
      liveness_score: 0.9,
      frame_count: 2,
      inter_frame_distance: 0.1,
      planarity_residual: null,
    });
  });

  it('displays planarity_residual, and renders null as "planarity check disabled"', async () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.frames.set(['f0', 'f1']);
    component.submit();
    const req = httpMock.expectOne('/v1/faces/liveness');
    req.flush({
      ok: true,
      liveness_score: 0.9,
      frame_count: 2,
      inter_frame_distance: 0.1,
      planarity_residual: null,
    });
    await fixture.whenStable();
    fixture.detectChanges();

    let text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('planarity check disabled');

    // A real numeric residual must render as the number, not the disabled
    // copy — otherwise this test would pass even if the component always
    // printed the disabled string regardless of the response.
    component.frames.set(['f0', 'f1']);
    component.submit();
    const req2 = httpMock.expectOne('/v1/faces/liveness');
    req2.flush({
      ok: true,
      liveness_score: 0.9,
      frame_count: 2,
      inter_frame_distance: 0.1,
      planarity_residual: 0.0734,
    });
    await fixture.whenStable();
    fixture.detectChanges();

    text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('0.0734');
    expect(text).not.toContain('planarity check disabled');
  });

  it('renders a 422 "face looks flat" detail as the spoof explanation', async () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.frames.set(['f0', 'f1']);
    component.submit();
    const req = httpMock.expectOne('/v1/faces/liveness');
    req.flush(
      { detail: 'liveness check failed (face looks flat: parallax=0.01 < 0.06)' },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('face looks flat');
    // The 422 spoof path must not be rendered through the server-fault
    // banner reserved for 503s.
    expect(component.serverFault()).toBe(false);
  });

  it('renders a 503 as a server configuration problem, not a capture failure', async () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.frames.set(['f0', 'f1']);
    component.submit();
    const req = httpMock.expectOne('/v1/faces/liveness');
    req.flush(
      { detail: 'liveness model not available (run scripts/download_liveness_model.py)' },
      { status: 503, statusText: 'Service Unavailable' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    expect(component.serverFault()).toBe(true);
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('not loaded on the server');
    expect(text.toLowerCase()).not.toContain('try again');
  });

  it('fires only one request when submit is invoked twice before the first resolves', async () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.frames.set(['f0', 'f1']);

    // Double-click "Check liveness": the second invocation must be
    // short-circuited while the first is still in flight. Asserted against
    // the real request queue rather than a spy call count — two full
    // multi-frame biometric payloads must not reach the wire, and a late
    // second response must not be able to overwrite the first verdict.
    component.submit();
    component.submit();

    const requests = httpMock.match('/v1/faces/liveness');
    expect(requests.length).toBe(1);
    expect(component.submitting()).toBe(true);

    requests[0].flush({
      ok: true,
      liveness_score: 0.9,
      frame_count: 2,
      inter_frame_distance: 0.1,
      planarity_residual: null,
    });
    await fixture.whenStable();

    // Cleared on success, so the panel is not left permanently blocked.
    expect(component.submitting()).toBe(false);
  });

  it('clears the in-flight guard after a failed request so the panel can retry', async () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.frames.set(['f0', 'f1']);
    component.submit();
    const req = httpMock.expectOne('/v1/faces/liveness');
    req.flush(
      { detail: 'liveness check failed (face looks flat: parallax=0.01 < 0.06)' },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();

    expect(component.submitting()).toBe(false);

    // And a subsequent submit genuinely reaches the wire, rather than
    // being blocked by a guard that was never released on the error path.
    component.frames.set(['f0', 'f1']);
    component.submit();
    httpMock.expectOne('/v1/faces/liveness').flush({
      ok: true,
      liveness_score: 0.9,
      frame_count: 2,
      inter_frame_distance: 0.1,
      planarity_residual: null,
    });
    await fixture.whenStable();
  });

  it('stops the camera stream when the component is destroyed', () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    fixture.detectChanges();

    const stopSpy = vi.spyOn(fixture.componentInstance.camera, 'stop');

    fixture.destroy();

    expect(stopSpy).toHaveBeenCalled();
  });

  // Finding 1 (whole-branch review): a failed camera.start() used to be
  // completely invisible. The error is rendered on the *no-stream* side of
  // the `@if (!stream())` guard, because that is the only branch a user
  // whose start() failed can ever see — <app-camera-preview>'s own
  // insecure-context banner lives in the @else and is therefore
  // unreachable in exactly the case it was written for.
  //
  // Driven through the real DOM control, not by calling startCamera()
  // directly: the bug was in the rendering surface as much as in the
  // missing try/catch, so a test that bypasses the template cannot
  // discriminate the fix. Mutating the template to move this block into
  // the @else branch, or removing the try/catch, both fail this test.
  it('renders the camera failure reason next to Start camera, and clears it on a later success', async () => {
    const fixture = TestBed.createComponent(LivenessComponent);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;

    const startButton = () =>
      Array.from(el.querySelectorAll('button')).find(
        (b) => b.textContent?.trim() === 'Start camera',
      ) as HTMLButtonElement;

    const camera = (
      fixture.componentInstance as unknown as {
        camera: { start: () => Promise<MediaStream> };
      }
    ).camera;

    const insecure = 'Camera access requires a secure context (HTTPS or localhost).';
    const startSpy = vi.spyOn(camera, 'start').mockRejectedValueOnce(new Error(insecure));

    // Scoped to the panel's own error element rather than the whole
    // textContent: jsdom reports window.isSecureContext === false, so once
    // a stream exists <app-camera-preview> renders its own banner with
    // similar wording. Asserting on this element is what distinguishes
    // "the panel told the user" from "the preview happens to say
    // something" — and the preview is precisely the surface that cannot be
    // reached when start() fails.
    const errorEl = () => el.querySelector('.liveness__camera-error');

    expect(errorEl()).toBeNull();

    startButton().click();
    await new Promise((r) => setTimeout(r, 0));
    await fixture.whenStable();

    // The service's own explanatory message reaches the screen verbatim...
    expect(errorEl()?.textContent ?? '').toContain(insecure);
    // ...rendered where the user actually is: still on the no-stream side,
    // with Start camera still offered. If this block were moved into the
    // @else branch (the shape that looks like a fix but is not), errorEl()
    // would be null here.
    expect(startButton()).toBeTruthy();

    // A retry that works must clear the stale explanation.
    startSpy.mockResolvedValueOnce({} as MediaStream);
    startButton().click();
    await new Promise((r) => setTimeout(r, 0));
    await fixture.whenStable();

    expect(errorEl()).toBeNull();
  });
});
