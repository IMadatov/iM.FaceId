import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { MatchingComponent } from './matching.component';

describe('MatchingComponent', () => {
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [MatchingComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('shows match=true with score and the effective threshold from the response', async () => {
    const fixture = TestBed.createComponent(MatchingComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.componentInstance.verifyFaceId = 'face-1';
    fixture.detectChanges();

    fixture.componentInstance.verify();
    const req = httpMock.expectOne('/v1/faces/face-1/verify');
    expect(req.request.method).toBe('POST');
    req.flush({
      face_id: 'face-1',
      match: true,
      score: 0.87,
      threshold: 0.4,
      liveness_score: null,
    });
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('0.87');
    expect(text).toContain('0.4');
    expect(text).toContain('true');
  });

  it('renders search hits sorted as returned, with face_id and score', async () => {
    const fixture = TestBed.createComponent(MatchingComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    fixture.componentInstance.search();
    const req = httpMock.expectOne('/v1/faces/search');
    expect(req.request.method).toBe('POST');
    req.flush({
      results: [
        { face_id: 'face-b', score: 0.91 },
        { face_id: 'face-a', score: 0.5 },
      ],
      threshold: 0.4,
      liveness_score: null,
    });
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    const bIndex = text.indexOf('face-b');
    const aIndex = text.indexOf('face-a');
    expect(bIndex).toBeGreaterThanOrEqual(0);
    expect(aIndex).toBeGreaterThan(bIndex);
    expect(text).toContain('0.91');
    expect(text).toContain('0.5');
  });

  it('sends limit and min_score as null when untouched', () => {
    const fixture = TestBed.createComponent(MatchingComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    fixture.componentInstance.search();
    const req = httpMock.expectOne('/v1/faces/search');
    expect(req.request.body.limit).toBeNull();
    expect(req.request.body.min_score).toBeNull();
    expect('limit' in req.request.body).toBe(true);
    expect('min_score' in req.request.body).toBe(true);
    req.flush({ results: [], threshold: 0.4, liveness_score: null });
  });

  it('renders an empty results array as "no matches" rather than a blank panel', async () => {
    const fixture = TestBed.createComponent(MatchingComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    fixture.componentInstance.search();
    const req = httpMock.expectOne('/v1/faces/search');
    req.flush({ results: [], threshold: 0.4, liveness_score: null });
    await fixture.whenStable();
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text.toLowerCase()).toContain('no matches');
  });

  it('never sends match_threshold override as anything but null until explicitly set, for verify', () => {
    const fixture = TestBed.createComponent(MatchingComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.componentInstance.verifyFaceId = 'face-1';
    fixture.detectChanges();

    fixture.componentInstance.verify();
    const req = httpMock.expectOne('/v1/faces/face-1/verify');
    expect(req.request.body.match_threshold).toBeNull();
    expect('match_threshold' in req.request.body).toBe(true);
    req.flush({
      face_id: 'face-1',
      match: false,
      score: 0.1,
      threshold: 0.4,
      liveness_score: null,
    });
  });

  it('stops the camera stream when the component is destroyed', () => {
    const fixture = TestBed.createComponent(MatchingComponent);
    fixture.detectChanges();

    const cameraService = (
      fixture.componentInstance as unknown as {
        camera: { stop: () => void };
      }
    ).camera;
    const stopSpy = vi.spyOn(cameraService, 'stop');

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
    const fixture = TestBed.createComponent(MatchingComponent);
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
    const errorEl = () => el.querySelector('.matching__camera-error');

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
