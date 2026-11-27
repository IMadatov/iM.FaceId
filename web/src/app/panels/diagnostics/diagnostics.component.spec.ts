import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { DiagnosticsComponent } from './diagnostics.component';

describe('DiagnosticsComponent', () => {
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [DiagnosticsComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('renders faces_count from /v1/stats', async () => {
    const fixture = TestBed.createComponent(DiagnosticsComponent);
    fixture.detectChanges();

    fixture.componentInstance.runStats();
    httpMock.expectOne('/v1/stats').flush({ faces_count: 42, store_ok: true, pipeline_ok: true });
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('42');
    expect(text).toContain('faces_count');
  });

  it('renders a 503 health response as a message error', async () => {
    const fixture = TestBed.createComponent(DiagnosticsComponent);
    fixture.detectChanges();

    fixture.componentInstance.runHealth();
    httpMock
      .expectOne('/health')
      .flush(
        { detail: 'liveness model not loaded' },
        { status: 503, statusText: 'Service Unavailable' },
      );
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('503');
    expect(text).toContain('liveness model not loaded');
  });

  // Finding 3 (whole-branch review). The harm from a double-click on these
  // three idempotent GETs is nil; the guard is here because divergence
  // between panels was itself a finding class of that review, and a
  // uniform guard removes a judgement call for the next reader. Covers
  // runCount() too, which previously had no test at all.
  it('fires one request per double-clicked diagnostics GET, and re-arms after a failure', async () => {
    const fixture = TestBed.createComponent(DiagnosticsComponent);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;

    const findButton = (label: string) =>
      Array.from(el.querySelectorAll('button')).find(
        (b) => b.textContent?.trim() === label,
      ) as HTMLButtonElement;

    for (const [label, url] of [
      ['GET /health', '/health'],
      ['GET /v1/stats', '/v1/stats'],
      ['GET /v1/faces/count', '/v1/faces/count'],
    ] as const) {
      findButton(label).click();
      findButton(label).click();
      httpMock.expectOne(url).flush({ ok: true });
      await fixture.whenStable();
      expect(findButton(label).disabled).toBe(false);
    }

    // Cleared on the error path too.
    findButton('GET /health').click();
    httpMock
      .expectOne('/health')
      .flush({ detail: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
    await fixture.whenStable();
    expect(findButton('GET /health').disabled).toBe(false);
  });
});
