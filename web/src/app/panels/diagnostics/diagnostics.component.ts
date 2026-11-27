import { Component, signal } from '@angular/core';
import { HttpErrorResponse } from '@angular/common/http';

import { FaceIdApiService } from '../../api/face-id-api.service';
import { normaliseError, NormalisedError } from '../../api/api-error';
import { JsonResultComponent } from '../../shared/json-result.component';

/**
 * Read-only diagnostics panel: GET /health, GET /v1/stats,
 * GET /v1/faces/count. Each operation keeps its own result/error signal so
 * one failing call never clobbers another's last-known-good output.
 *
 * State is held in signals rather than plain properties: this app is
 * zoneless, and an HTTP subscribe callback mutating a plain property would
 * never schedule a re-render — only a signal write (or a DOM event handler)
 * marks the component dirty.
 */
@Component({
  selector: 'app-diagnostics',
  standalone: true,
  imports: [JsonResultComponent],
  template: `
    <section>
      <h2>Diagnostics</h2>

      <div class="diagnostics__row">
        <button type="button" [disabled]="healthSubmitting()" (click)="runHealth()">
          GET /health
        </button>
        <app-json-result [result]="healthResult()" [error]="healthError()" />
      </div>

      <div class="diagnostics__row">
        <button type="button" [disabled]="statsSubmitting()" (click)="runStats()">
          GET /v1/stats
        </button>
        <app-json-result [result]="statsResult()" [error]="statsError()" />
      </div>

      <div class="diagnostics__row">
        <button type="button" [disabled]="countSubmitting()" (click)="runCount()">
          GET /v1/faces/count
        </button>
        <app-json-result [result]="countResult()" [error]="countError()" />
      </div>
    </section>
  `,
})
export class DiagnosticsComponent {
  /** In-flight guards. The harm from a double-click here is nil — these
   * are idempotent GETs — but the sweep is applied uniformly across every
   * submitting control in the UI on purpose: divergence between panels was
   * itself a finding class of the whole-branch review, and a uniform guard
   * removes a judgement call for the next reader. Cleared on both the next
   * and error callbacks. */
  readonly healthSubmitting = signal(false);
  readonly statsSubmitting = signal(false);
  readonly countSubmitting = signal(false);

  readonly healthResult = signal<unknown | null>(null);
  readonly healthError = signal<NormalisedError | null>(null);

  readonly statsResult = signal<unknown | null>(null);
  readonly statsError = signal<NormalisedError | null>(null);

  readonly countResult = signal<unknown | null>(null);
  readonly countError = signal<NormalisedError | null>(null);

  constructor(private readonly api: FaceIdApiService) {}

  runHealth(): void {
    if (this.healthSubmitting()) {
      return;
    }
    this.healthSubmitting.set(true);
    this.healthResult.set(null);
    this.healthError.set(null);
    this.api.health().subscribe({
      next: (res) => {
        this.healthSubmitting.set(false);
        this.healthResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.healthSubmitting.set(false);
        this.healthError.set(normaliseError(err));
      },
    });
  }

  runStats(): void {
    if (this.statsSubmitting()) {
      return;
    }
    this.statsSubmitting.set(true);
    this.statsResult.set(null);
    this.statsError.set(null);
    this.api.stats().subscribe({
      next: (res) => {
        this.statsSubmitting.set(false);
        this.statsResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.statsSubmitting.set(false);
        this.statsError.set(normaliseError(err));
      },
    });
  }

  runCount(): void {
    if (this.countSubmitting()) {
      return;
    }
    this.countSubmitting.set(true);
    this.countResult.set(null);
    this.countError.set(null);
    this.api.count().subscribe({
      next: (res) => {
        this.countSubmitting.set(false);
        this.countResult.set(res);
      },
      error: (err: HttpErrorResponse) => {
        this.countSubmitting.set(false);
        this.countError.set(normaliseError(err));
      },
    });
  }
}
