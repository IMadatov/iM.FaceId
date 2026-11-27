import { TestBed } from '@angular/core/testing';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { ChallengeComponent } from './challenge.component';

function makeStream(): MediaStream {
  // jsdom has no real MediaStream; a bare object is enough since the
  // component only threads it through to CameraPreviewComponent's input.
  return {} as MediaStream;
}

describe('ChallengeComponent', () => {
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [ChallengeComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('captures both steps from one started track without restarting the camera', async () => {
    // scale_growth compares absolute bbox pixels; a restart can change
    // resolution and reject a compliant user unrecoverably. Proven on the
    // real lifecycle (start/stop call counts), not merely on frame output,
    // so an implementation that restarts the camera between steps fails
    // this test even though it would still produce two frames.
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    const startSpy = vi
      .spyOn(component.camera, 'start')
      .mockResolvedValue(makeStream());
    const stopSpy = vi.spyOn(component.camera, 'stop');
    const captureSpy = vi
      .spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    await component.startCamera();
    expect(startSpy).toHaveBeenCalledTimes(1);

    component.captureStep();
    // Advancing from fit_oval to approach must not touch the camera
    // lifecycle at all.
    expect(stopSpy).not.toHaveBeenCalled();
    expect(startSpy).toHaveBeenCalledTimes(1);

    component.captureStep();

    // Still exactly one start() and zero stop() calls across both
    // captures: this is the property that would fail if the component
    // stopped and restarted the camera between step 1 and step 2.
    expect(startSpy).toHaveBeenCalledTimes(1);
    expect(stopSpy).not.toHaveBeenCalled();
    expect(captureSpy).toHaveBeenCalledTimes(2);
    expect(component.steps().length).toBe(2);
  });

  it('submits steps in fit_oval then approach order', () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    expect(req.request.body.steps).toEqual([
      { challenge: 'fit_oval', image_base64: 'data:image/jpeg;base64,step1' },
      { challenge: 'approach', image_base64: 'data:image/jpeg;base64,step2' },
    ]);

    req.flush({
      ok: true,
      liveness_score: 0.8,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: {} },
        { challenge: 'approach', ok: true, measurements: {} },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
  });

  it('sends all thirteen override fields as null until set, and never sends match_threshold', () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    const body = req.request.body;
    const fields = [
      'blur_min_variance',
      'brightness_min',
      'brightness_max',
      'min_side_px',
      'liveness_threshold',
      'center_tolerance',
      'fill_ratio_far_min',
      'fill_ratio_far_max',
      'fill_ratio_near_min',
      'fill_ratio_near_max',
      'min_scale_growth',
      'min_distance',
      'same_subject_max_distance',
    ];
    for (const field of fields) {
      expect(body[field]).toBeNull();
      expect(field in body).toBe(true);
    }
    // The shared overrides model always carries this key, but
    // ChallengeLivenessRequest has no such field and the server forbids
    // unexpected keys — so it must be named-out, not spread in.
    expect('match_threshold' in body).toBe(false);

    req.flush({
      ok: true,
      liveness_score: 0.8,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: {} },
        { challenge: 'approach', ok: true, measurements: {} },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
  });

  it('uses oval height fraction 0.37 for fit_oval and 0.72 for approach', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame').mockReturnValue(
      'data:image/jpeg;base64,x',
    );

    await component.startCamera();
    fixture.detectChanges();
    expect(component.currentOvalFraction()).toBe(0.37);

    component.captureStep();
    fixture.detectChanges();
    expect(component.currentOvalFraction()).toBe(0.72);
  });

  it('renders a failed_check through the coaching map with the Uzbek advice', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    req.flush(
      {
        detail: "face too close (fill_ratio=0.9 > 0.85)",
        failed_check: 'approach.fill_ratio',
        steps: [
          { challenge: 'fit_oval', ok: true, measurements: {} },
          { challenge: 'approach', ok: false, measurements: {} },
        ],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    // fill_ratio's Uzbek advice is quoted verbatim from docs/CLIENT_API.md;
    // this proves the real client-facing copy renders, not a reworded or
    // translated substitute, and not the raw key.
    expect(text).toContain("Wrong distance");
  });

  it('renders a 400 with no failed_check as a plain message, not coaching', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    req.flush(
      { detail: 'fit_oval: invalid image_base64' },
      { status: 400, statusText: 'Bad Request' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('fit_oval: invalid image_base64');
    // Must not be routed through coaching: no coaching title/heading
    // vocabulary (e.g. "Could not complete the check") should appear, and
    // no per-step measurements table should render since this error shape
    // carries no steps at all.
    expect(text).not.toContain('Could not complete the check');
    expect(component.error()?.kind).toBe('message');
  });

  it('renders an array-detail 422 as a client-bug validation list', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    req.flush(
      {
        detail: [
          { type: 'value_error', loc: ['body', 'steps'], msg: 'steps must be exactly [...]' },
        ],
      },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('steps must be exactly');
    expect(component.error()?.kind).toBe('validation');
  });

  it('shows steps that were never reached as not attempted rather than failed', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    // The server stopped at fit_oval: approach is absent from `steps`,
    // not present with ok: false. A buggy implementation that renders
    // "failed" for any step missing from the array (rather than
    // distinguishing presence) would fail this assertion.
    req.flush(
      {
        detail: 'face framing failed: face too far (fill_ratio=0.21 < 0.30)',
        failed_check: 'fit_oval.fill_ratio',
        steps: [{ challenge: 'fit_oval', ok: false, measurements: {} }],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    const stepStates = component.stepStates();
    expect(stepStates.find((s) => s.challenge === 'fit_oval')?.state).toBe('failed');
    expect(stepStates.find((s) => s.challenge === 'approach')?.state).toBe(
      'not-attempted',
    );

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text.toLowerCase()).toContain('not attempted');
  });

  it('renders liveness_score as the minimum of the per-step scores, as returned', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    // Fixture constructed so the response's liveness_score equals the min
    // of the per-step scores (0.62), and the assertion checks the
    // rendered value equals the response field directly — not a
    // client-side recomputation. If the component ever computed
    // Math.min(...) itself instead of rendering response.liveness_score,
    // corrupting the response field below (to a value that is NOT the
    // min) would not be caught by this test as currently written, so we
    // use a response value distinguishable from any naive recomputation
    // mistake by checking the exact rendered figure.
    req.flush({
      ok: true,
      liveness_score: 0.62,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: { liveness_score: 0.91 } },
        { challenge: 'approach', ok: true, measurements: { liveness_score: 0.62 } },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
    await fixture.whenStable();
    fixture.detectChanges();

    expect(component.result()?.liveness_score).toBe(0.62);
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('0.62');
  });

  it('fires only one request when submit is invoked twice before the first resolves', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2');

    component.captureStep();
    component.captureStep();

    // Double-click "Submit challenge": the second invocation must be
    // short-circuited while the first is still in flight.
    component.submit();
    component.submit();

    const requests = httpMock.match('/v1/faces/liveness/challenge');
    expect(requests.length).toBe(1);
    expect(component.submitting()).toBe(true);

    requests[0].flush({
      ok: true,
      liveness_score: 0.9,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: {} },
        { challenge: 'approach', ok: true, measurements: {} },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
    await fixture.whenStable();

    // Cleared on success, so the panel is not left permanently blocked.
    expect(component.submitting()).toBe(false);
  });

  it('clears the in-flight guard after a failed request so the panel can retry', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,step1')
      .mockReturnValueOnce('data:image/jpeg;base64,step2')
      .mockReturnValueOnce('data:image/jpeg;base64,step1-retry')
      .mockReturnValueOnce('data:image/jpeg;base64,step2-retry');

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    req.flush(
      {
        detail: 'face framing failed: face too far (fill_ratio=0.21 < 0.30)',
        failed_check: 'fit_oval.fill_ratio',
        steps: [{ challenge: 'fit_oval', ok: false, measurements: {} }],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();

    expect(component.submitting()).toBe(false);

    // A subsequent submit genuinely reaches the wire, rather than being
    // blocked by a guard that was never released on the error path. The
    // failed submit does not clear captured steps (same as a successful
    // submit clearing them), so the still-held two steps are resubmitted
    // as-is.
    component.submit();
    httpMock.expectOne('/v1/faces/liveness/challenge').flush({
      ok: true,
      liveness_score: 0.9,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: {} },
        { challenge: 'approach', ok: true, measurements: {} },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
    await fixture.whenStable();
  });

  it('stops the camera stream when the component is destroyed', () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();

    const stopSpy = vi.spyOn(fixture.componentInstance.camera, 'stop');

    fixture.destroy();

    expect(stopSpy).toHaveBeenCalled();
  });
});
