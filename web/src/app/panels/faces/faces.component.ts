import { Component, signal } from '@angular/core';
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
import type { FaceImageRequest, FaceListRequest, FaceListResponse } from '../../api/models';

const CLEAR_ALL_CONFIRMATION = 'DELETE ALL';

/**
 * Reads an image file as a FileReader data URL. The result (including the
 * `data:image/...;base64,` prefix) is sent to the server unchanged — the
 * API accepts the full data URL. The file never touches storage or logs.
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
 * Faces CRUD panel: enroll, check, update, exists, delete, clear-all, and
 * the paged list. Each operation keeps its own small, flat handler and its
 * own result/error signal pair rendered through JsonResultComponent.
 *
 * State lives in signals, not plain properties: this app is zoneless, and
 * an HTTP subscribe callback mutating a plain property would never
 * schedule a re-render.
 */
@Component({
  selector: 'app-faces',
  standalone: true,
  imports: [FormsModule, JsonResultComponent, OverrideFieldsComponent],
  template: `
    <section>
      <h2>Faces</h2>

      <div class="faces__row">
        <h3>Image</h3>
        <input type="file" accept="image/*" (change)="onFileSelected($event)" />
      </div>

      <app-override-fields [overrides]="overrides" />

      <div class="faces__row">
        <label>
          Liveness gate on enroll/check/update
          <input type="checkbox" [(ngModel)]="liveness" name="liveness" />
        </label>
      </div>

      <div class="faces__row">
        <label>
          face_id
          <input type="text" [(ngModel)]="faceId" name="faceId" />
        </label>
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!imageBase64" (click)="enroll()">
          Enroll
        </button>
        <app-json-result [result]="enrollResult()" [error]="enrollError()" />
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!imageBase64" (click)="check()">
          Check
        </button>
        <app-json-result [result]="checkResult()" [error]="checkError()" />
      </div>

      <div class="faces__row">
        <button
          type="button"
          [disabled]="!imageBase64 || !faceId"
          (click)="update()"
        >
          Update
        </button>
        <app-json-result [result]="updateResult()" [error]="updateError()" />
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!faceId" (click)="checkExists()">
          Exists
        </button>
        <app-json-result [result]="existsResult()" [error]="existsError()" />
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!faceId" (click)="deleteOne()">
          Delete
        </button>
        <app-json-result [result]="deleteResult()" [error]="deleteError()" />
      </div>

      <div class="faces__row faces__row--danger">
        <h3>Clear all faces</h3>
        <p>
          This permanently deletes every embedding in the store. Type
          <code>{{ clearAllConfirmationText }}</code> to enable the button.
        </p>
        <input
          type="text"
          name="clearAllConfirmation"
          [(ngModel)]="clearAllConfirmation"
        />
        <button
          type="button"
          [disabled]="clearAllConfirmation !== clearAllConfirmationText"
          (click)="clearAll()"
        >
          Delete all faces
        </button>
        <app-json-result [result]="clearAllResult()" [error]="clearAllError()" />
      </div>

      <div class="faces__row">
        <h3>List faces</h3>
        <label>
          limit
          <input type="number" name="listLimit" [(ngModel)]="listLimit" />
        </label>
        <label>
          offset
          <input type="number" name="listOffset" [(ngModel)]="listOffset" />
        </label>
        <button type="button" (click)="list()">List</button>
        @if (listResult()) {
          <p>
            total: {{ listResult()!.total }}, limit: {{ listResult()!.limit }}, offset:
            {{ listResult()!.offset }}
          </p>
        }
        <app-json-result [result]="listResult()" [error]="listError()" />
      </div>
    </section>
  `,
})
export class FacesComponent {
  readonly clearAllConfirmationText = CLEAR_ALL_CONFIRMATION;

  imageBase64: string | null = null;
  liveness = false;
  faceId = '';

  overrides: Overrides = createEmptyOverrides();

  readonly enrollResult = signal<unknown | null>(null);
  readonly enrollError = signal<NormalisedError | null>(null);

  readonly checkResult = signal<unknown | null>(null);
  readonly checkError = signal<NormalisedError | null>(null);

  readonly updateResult = signal<unknown | null>(null);
  readonly updateError = signal<NormalisedError | null>(null);

  readonly existsResult = signal<unknown | null>(null);
  readonly existsError = signal<NormalisedError | null>(null);

  readonly deleteResult = signal<unknown | null>(null);
  readonly deleteError = signal<NormalisedError | null>(null);

  clearAllConfirmation = '';
  readonly clearAllResult = signal<unknown | null>(null);
  readonly clearAllError = signal<NormalisedError | null>(null);

  listLimit: number | null = null;
  listOffset = 0;
  readonly listResult = signal<FaceListResponse | null>(null);
  readonly listError = signal<NormalisedError | null>(null);

  constructor(private readonly api: FaceIdApiService) {}

  async onFileSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) {
      return;
    }
    this.imageBase64 = await readFileAsDataUrl(file);
  }

  private buildImageRequest(): FaceImageRequest {
    return {
      image_base64: this.imageBase64 ?? '',
      liveness: this.liveness,
      blur_min_variance: this.overrides.blur_min_variance,
      brightness_min: this.overrides.brightness_min,
      brightness_max: this.overrides.brightness_max,
      min_side_px: this.overrides.min_side_px,
      liveness_threshold: this.overrides.liveness_threshold,
    };
  }

  enroll(): void {
    this.enrollResult.set(null);
    this.enrollError.set(null);
    this.api.enroll(this.buildImageRequest()).subscribe({
      next: (res) => this.enrollResult.set(res),
      error: (err: HttpErrorResponse) => this.enrollError.set(normaliseError(err)),
    });
  }

  check(): void {
    this.checkResult.set(null);
    this.checkError.set(null);
    this.api.check(this.buildImageRequest()).subscribe({
      next: (res) => this.checkResult.set(res),
      error: (err: HttpErrorResponse) => this.checkError.set(normaliseError(err)),
    });
  }

  update(): void {
    this.updateResult.set(null);
    this.updateError.set(null);
    this.api.update(this.faceId, this.buildImageRequest()).subscribe({
      next: (res) => this.updateResult.set(res),
      error: (err: HttpErrorResponse) => this.updateError.set(normaliseError(err)),
    });
  }

  checkExists(): void {
    this.existsResult.set(null);
    this.existsError.set(null);
    this.api.exists(this.faceId).subscribe({
      next: (res) => this.existsResult.set(res),
      error: (err: HttpErrorResponse) => this.existsError.set(normaliseError(err)),
    });
  }

  deleteOne(): void {
    this.deleteResult.set(null);
    this.deleteError.set(null);
    this.api.delete(this.faceId).subscribe({
      next: (res) => this.deleteResult.set(res),
      error: (err: HttpErrorResponse) => this.deleteError.set(normaliseError(err)),
    });
  }

  clearAll(): void {
    if (this.clearAllConfirmation !== this.clearAllConfirmationText) {
      return;
    }
    this.clearAllResult.set(null);
    this.clearAllError.set(null);
    this.api.clearAll().subscribe({
      next: (res) => this.clearAllResult.set(res),
      error: (err: HttpErrorResponse) => this.clearAllError.set(normaliseError(err)),
    });
  }

  list(): void {
    this.listResult.set(null);
    this.listError.set(null);
    const req: FaceListRequest = { limit: this.listLimit, offset: this.listOffset };
    this.api.list(req).subscribe({
      next: (res) => this.listResult.set(res),
      error: (err: HttpErrorResponse) => this.listError.set(normaliseError(err)),
    });
  }
}
