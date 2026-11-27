import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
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
    fixture.componentInstance.imageBase64.set('data:image/png;base64,abc');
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
    fixture.componentInstance.imageBase64.set('data:image/png;base64,abc');
    fixture.detectChanges();

    fixture.componentInstance.enroll();
    const req = httpMock.expectOne('/v1/faces');
    req.flush(
      {
        detail: [{ type: 'missing', loc: ['body', 'image_base64'], msg: 'Field required' }],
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
    fixture.componentInstance.imageBase64.set('data:image/png;base64,abc');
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
    fixture.componentInstance.clearAllConfirmation.set('not it');
    fixture.componentInstance.clearAll();
    httpMock.expectNone('/v1/faces');

    // The button itself must be disabled until the exact string is typed.
    const findButton = () =>
      Array.from((fixture.nativeElement as HTMLElement).querySelectorAll('button')).find((b) =>
        b.textContent?.includes('Delete all faces'),
      ) as HTMLButtonElement;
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
    expect(fixture.componentInstance.clearAllConfirmation()).toBe('DELETE ALL');
    expect(findButton().disabled).toBe(false);

    fixture.componentInstance.clearAll();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.method).toBe('DELETE');
    req.flush({ cleared: true, deleted_count: 5 });
  });

  // Finding 2 (whole-branch review). This test replaces one of the same
  // name that could not fail: it stubbed readAsDataURL to fire `onload`
  // *synchronously*, so the `await` in onFileSelected resolved inside the
  // DOM event handler's own turn and change detection ran anyway; and it
  // asserted the component property rather than the button, so the missing
  // re-render was invisible either way.
  //
  // Both halves are fixed here. The stub fires `onload` in a later task,
  // as a real FileReader does, and the assertion is on the rendered
  // button's `disabled` attribute reached through a real DOM `change`
  // event with no manual detectChanges() anywhere. Reverting imageBase64
  // to a plain property fails this test on the Enroll assertion.
  it('enables Enroll from a real async FileReader read and sends the data URL unstripped', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;

    const findButton = (label: string) =>
      Array.from(el.querySelectorAll('button')).find(
        (b) => b.textContent?.trim() === label,
      ) as HTMLButtonElement;

    expect(findButton('Enroll').disabled).toBe(true);
    expect(findButton('Check').disabled).toBe(true);

    const dataUrl = 'data:image/png;base64,ZmFrZS1pbWFnZS1ieXRlcw==';
    const fileReaderSpy = vi
      .spyOn(FileReader.prototype, 'readAsDataURL')
      .mockImplementation(function (this: FileReader) {
        // Asynchronous, as the browser really behaves: onload fires in a
        // later task, not inside readAsDataURL.
        setTimeout(() => {
          Object.defineProperty(this, 'result', { value: dataUrl, configurable: true });
          this.onload?.(new Event('load') as unknown as ProgressEvent<FileReader>);
        }, 0);
      });

    const input = el.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File([Uint8Array.from([1, 2, 3])], 'face.png', {
      type: 'image/png',
    });
    Object.defineProperty(input, 'files', { value: [file] });

    // Driven the way a user does: a real DOM change event, then nothing
    // but waiting. No detectChanges() — that call is what would paper over
    // a missing change-detection notification.
    input.dispatchEvent(new Event('change'));
    await new Promise((r) => setTimeout(r, 0));
    await fixture.whenStable();

    expect(findButton('Enroll').disabled).toBe(false);
    expect(findButton('Check').disabled).toBe(false);
    // Update additionally needs a face_id, so it stays disabled — proof the
    // assertions above are reading the real bindings and not a blanket
    // re-enable.
    expect(findButton('Update').disabled).toBe(true);

    // The data URL reaches the body with its prefix intact: the server
    // accepts the prefixed form as-is, and stripping it produces a decode
    // error that points nowhere near the cause.
    findButton('Enroll').click();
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
    fixture.componentInstance.imageBase64.set('data:image/png;base64,abc');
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
    fixture.componentInstance.imageBase64.set('data:image/png;base64,abc');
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

  // Finding 3 (whole-branch review), the data-corrupting instance. The
  // server mints a fresh uuid4 per request, so two POSTs for one person
  // leave two distinct face_ids and two embeddings permanently in the
  // store — only the second response's id is rendered, so the first
  // duplicate is invisible and skews every later 1:N search and group
  // rebuild. expectOne() is what discriminates: with the guard removed,
  // two requests are open and it throws.
  it('fires exactly one POST /v1/faces for a double-clicked Enroll, and re-arms after a failure', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    fixture.componentInstance.imageBase64.set('data:image/png;base64,abc');
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;

    const enroll = () =>
      Array.from(el.querySelectorAll('button')).find((b) =>
        b.textContent?.trim().startsWith('Enroll'),
      ) as HTMLButtonElement;

    enroll().click();
    enroll().click();

    const req = httpMock.expectOne('/v1/faces');
    req.flush({ face_id: 'face-1', liveness_score: null });
    await fixture.whenStable();

    // Guard cleared on the success path: the control is usable again.
    expect(enroll().disabled).toBe(false);

    // And cleared on the error path too — a guard cleared only on success
    // would brick the control permanently after one failed request.
    enroll().click();
    httpMock
      .expectOne('/v1/faces')
      .flush({ detail: 'boom' }, { status: 500, statusText: 'Internal Server Error' });
    await fixture.whenStable();
    expect(enroll().disabled).toBe(false);

    enroll().click();
    httpMock.expectOne('/v1/faces').flush({ face_id: 'face-2', liveness_score: null });
  });

  // Finding 6 (whole-branch review). The typed string is the only guard
  // this UI places on DELETE /v1/faces in a service with no
  // authentication anywhere, and it is single-use by design. Before the
  // fix it survived the wipe, so the button stayed enabled for the rest of
  // the session and one stray click wiped a freshly enrolled set.
  it('disarms the Delete all faces button again after a successful wipe', async () => {
    const fixture = TestBed.createComponent(FacesComponent);
    await fixture.whenStable();
    const el = fixture.nativeElement as HTMLElement;

    const findButton = () =>
      Array.from(el.querySelectorAll('button')).find((b) =>
        b.textContent?.includes('Delete all faces'),
      ) as HTMLButtonElement;
    const confirmationInput = el.querySelector(
      'input[name="clearAllConfirmation"]',
    ) as HTMLInputElement;

    expect(findButton().disabled).toBe(true);

    confirmationInput.value = 'DELETE ALL';
    confirmationInput.dispatchEvent(new Event('input'));
    await fixture.whenStable();
    expect(findButton().disabled).toBe(false);

    findButton().click();
    // Finding 3 also applies here: one DELETE, not two, for a double click.
    findButton().click();
    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.method).toBe('DELETE');
    req.flush({ cleared: true, deleted_count: 5 });
    await fixture.whenStable();

    // Re-armed only by a fresh deliberate act.
    expect(findButton().disabled).toBe(true);
    expect(fixture.componentInstance.clearAllConfirmation()).toBe('');

    // A failed wipe, by contrast, keeps the operator's stated intent so
    // they can retry without retyping.
    confirmationInput.value = 'DELETE ALL';
    confirmationInput.dispatchEvent(new Event('input'));
    await fixture.whenStable();
    findButton().click();
    httpMock
      .expectOne('/v1/faces')
      .flush({ detail: 'nope' }, { status: 500, statusText: 'Internal Server Error' });
    await fixture.whenStable();
    expect(findButton().disabled).toBe(false);
  });
});
