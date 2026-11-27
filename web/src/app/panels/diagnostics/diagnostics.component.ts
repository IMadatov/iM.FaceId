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
        <button type="button" (click)="runHealth()">GET /health</button>
        <app-json-result [result]="healthResult()" [error]="healthError()" />
      </div>

      <div class="diagnostics__row">
        <button type="button" (click)="runStats()">GET /v1/stats</button>
        <app-json-result [result]="statsResult()" [error]="statsError()" />
      </div>

      <div class="diagnostics__row">
        <button type="button" (click)="runCount()">GET /v1/faces/count</button>
        <app-json-result [result]="countResult()" [error]="countError()" />
      </div>
    </section>
  `,
})
export class DiagnosticsComponent {
  readonly healthResult = signal<unknown | null>(null);
  readonly healthError = signal<NormalisedError | null>(null);

  readonly statsResult = signal<unknown | null>(null);
  readonly statsError = signal<NormalisedError | null>(null);

  readonly countResult = signal<unknown | null>(null);
  readonly countError = signal<NormalisedError | null>(null);

  constructor(private readonly api: FaceIdApiService) {}

  runHealth(): void {
    this.healthResult.set(null);
    this.healthError.set(null);
    this.api.health().subscribe({
      next: (res) => this.healthResult.set(res),
      error: (err: HttpErrorResponse) => this.healthError.set(normaliseError(err)),
    });
  }

  runStats(): void {
    this.statsResult.set(null);
    this.statsError.set(null);
    this.api.stats().subscribe({
      next: (res) => this.statsResult.set(res),
      error: (err: HttpErrorResponse) => this.statsError.set(normaliseError(err)),
    });
  }

  runCount(): void {
    this.countResult.set(null);
    this.countError.set(null);
    this.api.count().subscribe({
      next: (res) => this.countResult.set(res),
      error: (err: HttpErrorResponse) => this.countError.set(normaliseError(err)),
    });
  }
}
