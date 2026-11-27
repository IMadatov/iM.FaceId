import { Component, OnDestroy, inject, signal } from '@angular/core';
import { HttpErrorResponse } from '@angular/common/http';
import { FormsModule } from '@angular/forms';

import { FaceIdApiService } from '../../api/face-id-api.service';
import { normaliseError, NormalisedError } from '../../api/api-error';
import { JsonResultComponent } from '../../shared/json-result.component';
import {
  createEmptyOverrides,
  OverrideFieldsComponent,
  Overrides,
} from '../../shared/override-fields.component';
import { CameraService } from '../../camera/camera.service';
import { CameraPreviewComponent } from '../../camera/camera-preview.component';
import type {
  FaceImageRequest,
  FaceSearchRequest,
  FaceVerifyRequest,
  SearchResponse,
  VerifyResponse,
} from '../../api/models';

/**
 * Reads an image file as a FileReader data URL. The result (including the
 * `data:image/...;base64,` prefix) is sent to the server unchanged — the
 * API accepts the full data URL. The file never touches storage or logs.
 *
 * Mirrors the identical helper in faces.component.ts; kept local rather
 * than imported because that one is not exported, and this is the only
 * other call site today.
 */
function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

/**
 * 1:1 verify and 1:N search panels. Both share one image source (file
 * picker or webcam capture via CameraService) and the common override
 * sub-form, with match_threshold shown only for verify.
 *
 * The server's echoed `threshold` on each response is rendered as-is; this
 * component never decides pass/fail, ordering, or filtering itself — that
 * is entirely the server's call to make.
 *
 * State lives in signals, not plain properties: this app is zoneless, and
 * an HTTP subscribe callback mutating a plain property would never
 * schedule a re-render.
 */
@Component({
  selector: 'app-matching',
  standalone: true,
  imports: [FormsModule, JsonResultComponent, OverrideFieldsComponent, CameraPreviewComponent],
  template: `
    <section>
      <h2>Matching</h2>

      <div class="matching__row">
        <h3>Image</h3>
        <input type="file" accept="image/*" (change)="onFileSelected($event)" />
      </div>

      <div class="matching__row">
        <h3>Camera</h3>
        @if (!stream()) {
          <button type="button" (click)="startCamera()">Start camera</button>
          <!-- Rendered on the no-stream side of the guard deliberately: a
               failed start() never sets the stream signal, so anything written in
               the @else branch (including <app-camera-preview>'s own
               insecure-context banner) can never be reached by a user whose
               camera failed to start. This is where they are standing. -->
          @if (cameraError()) {
            <p class="matching__camera-error">{{ cameraError() }}</p>
          }
        } @else {
          <app-camera-preview [stream]="stream()" [ovalHeightFraction]="0.7" />
          <div>
            <button type="button" (click)="captureFromCamera()">Capture frame</button>
            <button type="button" (click)="stopCamera()">Stop camera</button>
          </div>
        }
      </div>

      <app-override-fields [overrides]="overrides" [includeMatchThreshold]="true" />

      <div class="matching__row">
        <h3>Verify (1:1)</h3>
        <label>
          face_id
          <input type="text" name="verifyFaceId" [(ngModel)]="verifyFaceId" />
        </label>
        <button type="button" [disabled]="!imageBase64 || !verifyFaceId" (click)="verify()">
          Verify
        </button>
        <app-json-result [result]="verifyResult()" [error]="verifyError()" />
      </div>

      <div class="matching__row">
        <h3>Search (1:N)</h3>
        <label>
          limit
          <input type="number" name="searchLimit" [(ngModel)]="searchLimit" />
        </label>
        <label>
          min_score
          <input type="number" name="searchMinScore" [(ngModel)]="searchMinScore" />
        </label>
        <button type="button" [disabled]="!imageBase64" (click)="search()">Search</button>
        @if (searchResult()) {
          @if (searchResult()!.results.length === 0) {
            <p>No matches.</p>
          } @else {
            <ul>
              @for (hit of searchResult()!.results; track hit.face_id) {
                <li>{{ hit.face_id }}: {{ hit.score }}</li>
              }
            </ul>
          }
        }
        <app-json-result [result]="searchResult()" [error]="searchError()" />
      </div>
    </section>
  `,
  styles: `
    .matching__camera-error {
      color: #c00;
      border: 1px solid #c00;
      padding: 0.5rem;
    }
  `,
})
export class MatchingComponent implements OnDestroy {
  protected readonly camera = inject(CameraService);

  imageBase64: string | null = null;
  verifyFaceId = '';
  searchLimit: number | null = null;
  searchMinScore: number | null = null;

  overrides: Overrides = createEmptyOverrides();

  readonly stream = signal<MediaStream | null>(null);

  /** Why a signal and not a plain property: it is written from the catch of
   * an `async` method, i.e. after an `await`, and this app is zoneless. */
  readonly cameraError = signal<string | null>(null);

  readonly verifyResult = signal<VerifyResponse | null>(null);
  readonly verifyError = signal<NormalisedError | null>(null);

  readonly searchResult = signal<SearchResponse | null>(null);
  readonly searchError = signal<NormalisedError | null>(null);

  constructor(private readonly api: FaceIdApiService) {}

  ngOnDestroy(): void {
    // A MediaStream holds the physical camera; stop it on destroy (not
    // only on an explicit button press) so navigating away never leaves
    // the camera light on.
    this.camera.stop();
  }

  async onFileSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) {
      return;
    }
    this.imageBase64 = await readFileAsDataUrl(file);
  }

  /**
   * `CameraService.start()` rejects with a hand-written explanatory message
   * for every failure mode it knows about (insecure context, absent
   * `getUserMedia`, no frame size within 3 s) and with the browser's own
   * `NotAllowedError`/`NotReadableError` for a denied permission or a
   * device held elsewhere. Without this catch the rejection is unhandled,
   * `stream` stays null, and the panel's visible text is byte-identical to
   * before the click — the spec's named anti-goal, a silently dead camera.
   */
  async startCamera(): Promise<void> {
    try {
      const stream = await this.camera.start();
      // Cleared only on a success, so a retry that works clears the
      // previous explanation rather than leaving it stale on screen.
      this.cameraError.set(null);
      this.stream.set(stream);
    } catch (err) {
      this.cameraError.set(err instanceof Error ? err.message : 'The camera could not be started.');
    }
  }

  captureFromCamera(): void {
    this.imageBase64 = this.camera.captureFrame();
  }

  stopCamera(): void {
    this.camera.stop();
    this.stream.set(null);
  }

  private buildImageRequest(): FaceImageRequest {
    return {
      image_base64: this.imageBase64 ?? '',
      liveness: false,
      blur_min_variance: this.overrides.blur_min_variance,
      brightness_min: this.overrides.brightness_min,
      brightness_max: this.overrides.brightness_max,
      min_side_px: this.overrides.min_side_px,
      liveness_threshold: this.overrides.liveness_threshold,
    };
  }

  verify(): void {
    this.verifyResult.set(null);
    this.verifyError.set(null);
    const req: FaceVerifyRequest = {
      ...this.buildImageRequest(),
      match_threshold: this.overrides.match_threshold,
    };
    this.api.verify(this.verifyFaceId, req).subscribe({
      next: (res) => this.verifyResult.set(res),
      error: (err: HttpErrorResponse) => this.verifyError.set(normaliseError(err)),
    });
  }

  search(): void {
    this.searchResult.set(null);
    this.searchError.set(null);
    const req: FaceSearchRequest = {
      ...this.buildImageRequest(),
      limit: this.searchLimit,
      min_score: this.searchMinScore,
    };
    this.api.search(req).subscribe({
      next: (res) => this.searchResult.set(res),
      error: (err: HttpErrorResponse) => this.searchError.set(normaliseError(err)),
    });
  }
}
