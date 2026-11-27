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
import { readFileAsDataUrl } from '../../shared/read-file-as-data-url';
import type { FaceImageRequest, FaceListRequest, FaceListResponse } from '../../api/models';

const CLEAR_ALL_CONFIRMATION = 'DELETE ALL';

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
        <button type="button" [disabled]="!imageBase64() || enrollSubmitting()" (click)="enroll()">
          {{ enrollSubmitting() ? 'Enrolling…' : 'Enroll' }}
        </button>
        <app-json-result [result]="enrollResult()" [error]="enrollError()" />
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!imageBase64() || checkSubmitting()" (click)="check()">
          {{ checkSubmitting() ? 'Checking…' : 'Check' }}
        </button>
        <app-json-result [result]="checkResult()" [error]="checkError()" />
      </div>

      <div class="faces__row">
        <button
          type="button"
          [disabled]="!imageBase64() || !faceId || updateSubmitting()"
          (click)="update()"
        >
          {{ updateSubmitting() ? 'Updating…' : 'Update' }}
        </button>
        <app-json-result [result]="updateResult()" [error]="updateError()" />
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!faceId || existsSubmitting()" (click)="checkExists()">
          {{ existsSubmitting() ? 'Checking…' : 'Exists' }}
        </button>
        <app-json-result [result]="existsResult()" [error]="existsError()" />
      </div>

      <div class="faces__row">
        <button type="button" [disabled]="!faceId || deleteSubmitting()" (click)="deleteOne()">
          {{ deleteSubmitting() ? 'Deleting…' : 'Delete' }}
        </button>
        <app-json-result [result]="deleteResult()" [error]="deleteError()" />
      </div>

      <div class="faces__row faces__row--danger">
        <h3>Clear all faces</h3>
        <p>
          This permanently deletes every embedding in the store. Type
          <code>{{ clearAllConfirmationText }}</code> to enable the button.
        </p>
        <input type="text" name="clearAllConfirmation" [(ngModel)]="clearAllConfirmation" />
        <button
          type="button"
          [disabled]="clearAllConfirmation() !== clearAllConfirmationText || clearAllSubmitting()"
          (click)="clearAll()"
        >
          {{ clearAllSubmitting() ? 'Deleting…' : 'Delete all faces' }}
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
        <button type="button" [disabled]="listSubmitting()" (click)="list()">
          {{ listSubmitting() ? 'Listing…' : 'List' }}
        </button>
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

  /** A signal, not a plain property. It is written after `await
   * readFileAsDataUrl(file)` — i.e. from a later task, outside any DOM
   * event handler — and this app is zoneless, so a plain-property write
   * there notifies nothing and the `[disabled]="!imageBase64()"` bindings
   * below are never re-evaluated. That was finding 2 of the whole-branch
   * review: Enroll/Check/Update stayed disabled with an image loaded. */
  readonly imageBase64 = signal<string | null>(null);
  liveness = false;
  faceId = '';

  overrides: Overrides = createEmptyOverrides();

  /** One in-flight guard per submitting control. Each is set before the
   * request goes out and cleared on *both* the next and error callbacks:
   * a guard cleared only on success permanently bricks its control after
   * the first failure. The buttons bind these additively, but the handlers
   * short-circuit on them too — a disabled attribute is not a guard if
   * anything else can invoke the handler. */
  readonly enrollSubmitting = signal(false);
  readonly checkSubmitting = signal(false);
  readonly updateSubmitting = signal(false);
  readonly existsSubmitting = signal(false);
  readonly deleteSubmitting = signal(false);
  readonly clearAllSubmitting = signal(false);
  readonly listSubmitting = signal(false);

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

  /** A signal, not a plain property: it is reset from the clearAll success
   * callback, i.e. asynchronously, and in this zoneless app a plain write
   * there would leave the button's [disabled] binding un-re-evaluated —
   * the same class of defect as finding 2, in the one place in the UI
   * where getting it wrong leaves a destructive control armed. */
  readonly clearAllConfirmation = signal('');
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
    this.imageBase64.set(await readFileAsDataUrl(file));
  }

  private buildImageRequest(): FaceImageRequest {
    return {
      image_base64: this.imageBase64() ?? '',
      liveness: this.liveness,
      blur_min_variance: this.overrides.blur_min_variance,
      brightness_min: this.overrides.brightness_min,
      brightness_max: this.overrides.brightness_max,
      min_side_px: this.overrides.min_side_px,
      liveness_threshold: this.overrides.liveness_threshold,
    };
  }

  /** The data-corrupting double-submit: the server mints a fresh uuid4
   * per request, so two POSTs for one person leave two distinct face_ids
   * and two embeddings permanently in the store. Only the second
   * response's face_id is rendered, so the first duplicate is invisible
   * and skews every later 1:N search and group rebuild. */
  enroll(): void {
    if (this.enrollSubmitting()) {
      return;
    }
    this.enrollSubmitting.set(true);
    this.enrollResult.set(null);
    this.enrollError.set(null);
    this.api.enroll(this.buildImageRequest()).subscribe({
      next: (res) => {
        this.enrollSubmitting.set(false);
        this.enrollResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.enrollSubmitting.set(false);
        this.enrollError.set(normaliseError(err));
      },
    });
  }

  check(): void {
    if (this.checkSubmitting()) {
      return;
    }
    this.checkSubmitting.set(true);
    this.checkResult.set(null);
    this.checkError.set(null);
    this.api.check(this.buildImageRequest()).subscribe({
      next: (res) => {
        this.checkSubmitting.set(false);
        this.checkResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.checkSubmitting.set(false);
        this.checkError.set(normaliseError(err));
      },
    });
  }

  update(): void {
    if (this.updateSubmitting()) {
      return;
    }
    this.updateSubmitting.set(true);
    this.updateResult.set(null);
    this.updateError.set(null);
    this.api.update(this.faceId, this.buildImageRequest()).subscribe({
      next: (res) => {
        this.updateSubmitting.set(false);
        this.updateResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.updateSubmitting.set(false);
        this.updateError.set(normaliseError(err));
      },
    });
  }

  checkExists(): void {
    if (this.existsSubmitting()) {
      return;
    }
    this.existsSubmitting.set(true);
    this.existsResult.set(null);
    this.existsError.set(null);
    this.api.exists(this.faceId).subscribe({
      next: (res) => {
        this.existsSubmitting.set(false);
        this.existsResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.existsSubmitting.set(false);
        this.existsError.set(normaliseError(err));
      },
    });
  }

  deleteOne(): void {
    if (this.deleteSubmitting()) {
      return;
    }
    this.deleteSubmitting.set(true);
    this.deleteResult.set(null);
    this.deleteError.set(null);
    this.api.delete(this.faceId).subscribe({
      next: (res) => {
        this.deleteSubmitting.set(false);
        this.deleteResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.deleteSubmitting.set(false);
        this.deleteError.set(normaliseError(err));
      },
    });
  }

  clearAll(): void {
    if (this.clearAllSubmitting()) {
      return;
    }
    if (this.clearAllConfirmation() !== this.clearAllConfirmationText) {
      return;
    }
    this.clearAllSubmitting.set(true);
    this.clearAllResult.set(null);
    this.clearAllError.set(null);
    this.api.clearAll().subscribe({
      next: (res) => {
        this.clearAllSubmitting.set(false);
        // Finding 6: the typed confirmation is the only guard this UI
        // places on DELETE /v1/faces, in a service with no authentication
        // anywhere, and it is single-use by design. Reset it on success so
        // the button re-arms only on a fresh deliberate act — otherwise it
        // stays enabled for the rest of the session and one stray click
        // wipes a freshly enrolled set, with no second confirmation and no
        // undo. Deliberately NOT reset on the error path: a failed wipe
        // leaves the operator's stated intent intact so they can retry
        // without retyping.
        this.clearAllConfirmation.set('');
        this.clearAllResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.clearAllSubmitting.set(false);
        this.clearAllError.set(normaliseError(err));
      },
    });
  }

  list(): void {
    if (this.listSubmitting()) {
      return;
    }
    this.listSubmitting.set(true);
    this.listResult.set(null);
    this.listError.set(null);
    const req: FaceListRequest = { limit: this.listLimit, offset: this.listOffset };
    this.api.list(req).subscribe({
      next: (res) => {
        this.listSubmitting.set(false);
        this.listResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.listSubmitting.set(false);
        this.listError.set(normaliseError(err));
      },
    });
  }
}
