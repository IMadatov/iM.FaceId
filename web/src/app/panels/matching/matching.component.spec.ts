import { TestBed } from '@angular/core/testing';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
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

    const cameraService = (fixture.componentInstance as unknown as {
      camera: { stop: () => void };
    }).camera;
    const stopSpy = vi.spyOn(cameraService, 'stop');

    fixture.destroy();

    expect(stopSpy).toHaveBeenCalled();
  });
});
