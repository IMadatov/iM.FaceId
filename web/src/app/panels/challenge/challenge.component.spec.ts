import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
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

    const startSpy = vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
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
    vi.spyOn(component.camera, 'captureFrame').mockReturnValue('data:image/jpeg;base64,x');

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
    // `min_side` is a row that genuinely carries Uzbek copy in
    // docs/CLIENT_API.md, unlike `fill_ratio` whose advice is English.
    req.flush(
      {
        detail: 'face too small (min_side=40 < 80)',
        failed_check: 'fit_oval.min_side',
        steps: [{ challenge: 'fit_oval', ok: false, measurements: {} }],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    const root = fixture.nativeElement as HTMLElement;
    const titleEl = root.querySelector('.challenge__coaching .challenge__heading');
    const adviceEl = root.querySelector('.challenge__coaching p:not(.challenge__heading)');

    // Scoped to the advice element specifically, so a title that merely
    // shares a prefix with the advice cannot satisfy this. The Uzbek
    // string is asserted exactly, character for character, as quoted
    // verbatim from docs/CLIENT_API.md — a translation, rewording, or
    // "fix" of this copy fails here.
    expect(adviceEl?.textContent?.trim()).toBe('Kameraga yaqinlashing.');
    // And the English title is distinct from the Uzbek advice, proving
    // both halves of the coaching entry reach the view in the right slots.
    expect(titleEl?.textContent?.trim()).toBe('Face too small');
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
    expect(stepStates.find((s) => s.challenge === 'approach')?.state).toBe('not-attempted');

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
    // The response's liveness_score (0.41) is deliberately NOT the minimum
    // of the per-step scores (min(0.91, 0.62) = 0.62). That makes this test
    // discriminate: a render-the-field implementation shows 0.41 and
    // passes, while any client-side Math.min would show 0.62 and fail.
    req.flush({
      ok: true,
      liveness_score: 0.41,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: { liveness_score: 0.91 } },
        { challenge: 'approach', ok: true, measurements: { liveness_score: 0.62 } },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
    await fixture.whenStable();
    fixture.detectChanges();

    // Scoped to the element that renders the aggregate score, so the
    // per-step measurements table (which also contains 0.62 and 0.91)
    // cannot satisfy the assertion, and deleting the aggregate line
    // entirely fails rather than silently passing.
    const scoreEl = (fixture.nativeElement as HTMLElement).querySelector(
      '.challenge__liveness-score',
    );
    expect(scoreEl).not.toBeNull();
    expect(scoreEl?.textContent?.trim()).toBe('0.41');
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

  it('resets all steps at once and re-captures fit_oval then approach on one camera session', async () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    const startSpy = vi.spyOn(component.camera, 'start').mockResolvedValue(makeStream());
    const stopSpy = vi.spyOn(component.camera, 'stop');
    vi.spyOn(component.camera, 'captureFrame')
      .mockReturnValueOnce('data:image/jpeg;base64,first1')
      .mockReturnValueOnce('data:image/jpeg;base64,first2')
      .mockReturnValueOnce('data:image/jpeg;base64,retry1')
      .mockReturnValueOnce('data:image/jpeg;base64,retry2');

    await component.startCamera();
    component.captureStep();
    component.captureStep();
    expect(component.steps().length).toBe(2);

    // The retry affordance clears every step at once — never a partial
    // removal, which would leave the next capture mislabelled and send a
    // duplicate step label the server rejects as malformed.
    component.resetSteps();
    expect(component.steps().length).toBe(0);

    component.captureStep();
    component.captureStep();
    component.submit();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    // Correct labels and correct order after the reset — not
    // [approach, approach], which is what a per-step removal produced.
    expect(req.request.body.steps).toEqual([
      { challenge: 'fit_oval', image_base64: 'data:image/jpeg;base64,retry1' },
      { challenge: 'approach', image_base64: 'data:image/jpeg;base64,retry2' },
    ]);

    // And Review Focus 3 still holds across the whole retry sequence: one
    // start(), zero stop()s. A reset that stopped and restarted the camera
    // could be handed a different resolution, shifting the absolute bbox
    // pixels cross_step.scale_growth compares.
    expect(startSpy).toHaveBeenCalledTimes(1);
    expect(stopSpy).not.toHaveBeenCalled();

    req.flush({
      ok: true,
      liveness_score: 0.9,
      steps: [
        { challenge: 'fit_oval', ok: true, measurements: {} },
        { challenge: 'approach', ok: true, measurements: {} },
      ],
      cross_step: { scale_growth: 1.4, inter_frame_distance: 0.1 },
    });
  });

  it('renders a 503 liveness_ready as a server configuration problem, with copy from the coaching table', async () => {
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
        detail: 'liveness model not available (run scripts/download_liveness_model.py)',
        failed_check: 'fit_oval.liveness_ready',
        steps: [],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
      { status: 503, statusText: 'Service Unavailable' },
    );
    await fixture.whenStable();
    fixture.detectChanges();

    expect(component.serverFault()).toBe(true);

    // The banner's copy is the coaching table's `liveness_ready` row, not
    // a hand-rolled duplicate that could drift from docs/CLIENT_API.md.
    const entry = component.serverFaultEntry();
    expect(entry?.serverFault).toBe(true);
    const banner = (fixture.nativeElement as HTMLElement).querySelector('.challenge__server-fault');
    expect(banner).not.toBeNull();
    const bannerText = banner?.textContent ?? '';
    expect(bannerText).toContain(entry!.title);
    expect(bannerText).toContain(entry!.advice);
    // Named as an operator action, so it does not read as a user error.
    expect(bannerText).toContain('download_liveness_model.py');
  });

  it('stops the camera stream when the component is destroyed', () => {
    const fixture = TestBed.createComponent(ChallengeComponent);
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
    const fixture = TestBed.createComponent(ChallengeComponent);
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
    const errorEl = () => el.querySelector('.challenge__camera-error');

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
    startSpy.mockResolvedValueOnce(makeStream());
    startButton().click();
    await new Promise((r) => setTimeout(r, 0));
    await fixture.whenStable();

    expect(errorEl()).toBeNull();
  });
});
