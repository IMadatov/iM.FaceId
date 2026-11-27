import { TestBed } from '@angular/core/testing';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { FacesComponent } from './faces.component';

describe('FacesComponent', () => {
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [FacesComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('enrolls and displays the returned face_id', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    fixture.componentInstance.enroll();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.method).toBe('POST');
    req.flush({ face_id: 'face-123', liveness_score: null });
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('face-123');
  });

  it('renders an array-detail 422 as a validation list, not a coaching prompt', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    fixture.componentInstance.enroll();
    const req = httpMock.expectOne('/v1/faces');
    req.flush(
      {
        detail: [
          { type: 'missing', loc: ['body', 'image_base64'], msg: 'Field required' },
        ],
      },
      { status: 422, statusText: 'Unprocessable Entity' },
    );
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('body.image_base64');
    expect(text).toContain('Field required');
    // Must not render coaching copy (none of the Uzbek coaching strings).
    expect(text).not.toContain("ko'rinmayapti");
  });

  it('renders a 503 liveness failure as a server configuration problem naming the download script', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.componentInstance.liveness = true;
    fixture.detectChanges();

    fixture.componentInstance.check();
    const req = httpMock.expectOne('/v1/faces/check');
    req.flush(
      { detail: 'liveness model not loaded: run scripts/download_liveness_model.py' },
      { status: 503, statusText: 'Service Unavailable' },
    );
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('503');
    expect(text).toContain('scripts/download_liveness_model.py');
  });

  it('requires a typed confirmation before calling clearAll', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.detectChanges();

    // A click with an empty/wrong confirmation must not call the API.
    fixture.componentInstance.clearAllConfirmation = 'not it';
    fixture.componentInstance.clearAll();
    httpMock.expectNone('/v1/faces');

    // The button itself must be disabled until the exact string is typed.
    const findButton = () =>
      Array.from(
        (fixture.nativeElement as HTMLElement).querySelectorAll('button'),
      ).find((b) => b.textContent?.includes('Delete all faces')) as HTMLButtonElement;
    const confirmationInput = (fixture.nativeElement as HTMLElement).querySelector(
      'input[name="clearAllConfirmation"]',
    ) as HTMLInputElement;

    fixture.detectChanges();
    expect(findButton().disabled).toBe(true);

    // Drive the real input via DOM events, as a user typing would, rather
    // than mutating the component property directly.
    confirmationInput.value = 'DELETE ALL';
    confirmationInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    await fixture.whenStable();
    expect(fixture.componentInstance.clearAllConfirmation).toBe('DELETE ALL');
    expect(findButton().disabled).toBe(false);

    fixture.componentInstance.clearAll();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.method).toBe('DELETE');
    req.flush({ cleared: true, deleted_count: 5 });
  });

  it('sends the FileReader data URL unchanged, without stripping the prefix', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.detectChanges();

    const dataUrl = 'data:image/png;base64,ZmFrZS1pbWFnZS1ieXRlcw==';
    const file = new File([Uint8Array.from([1, 2, 3])], 'face.png', {
      type: 'image/png',
    });

    const fileReaderSpy = vi
      .spyOn(FileReader.prototype, 'readAsDataURL')
      .mockImplementation(function (this: FileReader) {
        Object.defineProperty(this, 'result', { value: dataUrl, configurable: true });
        this.onload?.(new Event('load') as unknown as ProgressEvent<FileReader>);
      });

    const input = document.createElement('input');
    Object.defineProperty(input, 'files', { value: [file] });
    await fixture.componentInstance.onFileSelected({ target: input } as unknown as Event);

    expect(fixture.componentInstance.imageBase64).toBe(dataUrl);
    expect(fixture.componentInstance.imageBase64?.startsWith('data:image/png;base64,')).toBe(
      true,
    );

    fixture.componentInstance.enroll();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.body.image_base64).toBe(dataUrl);
    req.flush({ face_id: 'face-1', liveness_score: null });

    fileReaderSpy.mockRestore();
  });

  it('pages /v1/faces/list and shows total, limit and offset from the response', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.detectChanges();

    fixture.componentInstance.listOffset = 20;
    fixture.componentInstance.list();

    const req = httpMock.expectOne('/v1/faces/list');
    expect(req.request.method).toBe('POST');
    expect(req.request.body.limit).toBeNull();
    expect(req.request.body.offset).toBe(20);
    req.flush({ face_ids: ['a', 'b'], total: 57, limit: 10, offset: 20 });
    await fixture.whenStable();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('57');
    expect(text).toContain('10');
    expect(text).toContain('20');
  });

  it('never sends overrides as anything but null until explicitly set', () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    fixture.componentInstance.enroll();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.body.blur_min_variance).toBeNull();
    expect(req.request.body.brightness_min).toBeNull();
    expect(req.request.body.brightness_max).toBeNull();
    expect(req.request.body.min_side_px).toBeNull();
    expect(req.request.body.liveness_threshold).toBeNull();
    expect('blur_min_variance' in req.request.body).toBe(true);
    req.flush({ face_id: 'face-1', liveness_score: null });
  });

  it('sends only the edited override field, leaving every other field null, after a real DOM edit', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.componentInstance.imageBase64 = 'data:image/png;base64,abc';
    fixture.detectChanges();

    const minSideInput = (fixture.nativeElement as HTMLElement).querySelector(
      'input[name="min_side_px"]',
    ) as HTMLInputElement;
    minSideInput.value = '200';
    minSideInput.dispatchEvent(new Event('input'));
    fixture.detectChanges();
    await fixture.whenStable();

    fixture.componentInstance.enroll();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.body.min_side_px).toBe(200);
    expect(req.request.body.blur_min_variance).toBeNull();
    expect(req.request.body.brightness_min).toBeNull();
    expect(req.request.body.brightness_max).toBeNull();
    expect(req.request.body.liveness_threshold).toBeNull();
    req.flush({ face_id: 'face-1', liveness_score: null });
  });
});
