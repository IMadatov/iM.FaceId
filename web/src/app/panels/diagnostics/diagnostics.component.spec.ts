import { TestBed } from '@angular/core/testing';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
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
    httpMock
      .expectOne('/v1/stats')
      .flush({ faces_count: 42, store_ok: true, pipeline_ok: true });
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('42');
    expect(text).toContain('faces_count');
  });

  it('renders a 503 health response as a message error', async () => {
    const fixture = TestBed.createComponent(DiagnosticsComponent);
    fixture.detectChanges();

    fixture.componentInstance.runHealth();
    httpMock.expectOne('/health').flush(
      { detail: 'liveness model not loaded' },
      { status: 503, statusText: 'Service Unavailable' },
    );
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('503');
    expect(text).toContain('liveness model not loaded');
  });
});
