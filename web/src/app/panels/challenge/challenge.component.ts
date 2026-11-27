import { Component, OnDestroy, inject, signal } from '@angular/core';
import { HttpErrorResponse } from '@angular/common/http';
import { FormsModule } from '@angular/forms';

import { FaceIdApiService } from '../../api/face-id-api.service';
import { normaliseError, NormalisedError } from '../../api/api-error';
import { coachingFor, type CoachingEntry } from '../../api/coaching';
import { JsonResultComponent } from '../../shared/json-result.component';
import {
  createEmptyOverrides,
  OverrideFieldsComponent,
  Overrides,
} from '../../shared/override-fields.component';
import { CameraService } from '../../camera/camera.service';
import { CameraPreviewComponent } from '../../camera/camera-preview.component';
import type {
  ChallengeLivenessRequest,
  ChallengeLivenessResponse,
  ChallengeName,
  ChallengeStep,
  StepResult,
} from '../../api/models';

/**
 * Step order the server requires (`EXPECTED_ORDER` in
 * app/api/challenge_schemas.py) and the oval guide fraction for each step.
 *
 * The fractions (0.37, 0.72) are deliberately tighter than the server's
 * fill-ratio bands (0.30-0.45 for fit_oval, 0.60-0.85 for approach): a user
 * who fills the drawn oval lands inside the server's band with margin on
 * both sides rather than on its edge. These are display geometry, not a
 * read of the server's configured bands, and are not "corrected" toward
 * the band centres.
 */
const STEP_ORDER: ChallengeName[] = ['fit_oval', 'approach'];
const OVAL_FRACTION: Record<ChallengeName, number> = {
  fit_oval: 0.37,
  approach: 0.72,
};

/** Three states a step can render in, driven off `steps[]`'s contents
 * rather than off a count or index assumption: the server stops at the
 * first failing step, so a step absent from the array was never reached —
 * rendering it as "failed" would misinform a tuning user about where the
 * flow actually broke. */
type StepState = 'ok' | 'failed' | 'not-attempted';

interface StepStateRow {
  challenge: ChallengeName;
  state: StepState;
  result: StepResult | null;
}

/**
 * Two-step challenge-response liveness panel: `fit_oval` then `approach`,
 * captured from a single `CameraService.start()` session (Review Focus
 * item 3 — `cross_step.scale_growth` compares absolute bbox pixels, so a
 * mid-flow resolution change from restarting the camera would reject a
 * compliant user with no way to recover). The camera is started once and
 * stopped only when the flow ends or the component is destroyed; stepping
 * between fit_oval and approach never touches `start()`/`stop()`.
 *
 * `OverrideFieldsComponent` is reused with `includeMatchThreshold` false
 * for the five fields it shares with every image-quality gated request.
 * `ChallengeLivenessRequest` has eight challenge-specific fields the
 * shared form does not carry; those are local number inputs here rather
 * than additions to the shared component, so no other panel inherits
 * fields it never uses. The shared overrides model always carries a
 * `match_threshold` key (used only by verify-style endpoints), so the
 * request body is built by naming each field explicitly rather than
 * spreading the whole overrides object — `ChallengeLivenessRequest` has no
 * such field and the server's `extra="forbid"` would turn a stray key
 * into a 422.
 *
 * `liveness_score` is rendered exactly as `response.liveness_score` — no
 * client-side `Math.min` or equivalent. The server already computed it;
 * recomputing it client-side would silently disagree with the server the
 * moment its aggregation changes.
 *
 * State is signal-based throughout (zoneless app: a plain property
 * written from an HTTP subscribe callback or from captureStep() would
 * never schedule a re-render).
 */
@Component({
  selector: 'app-challenge',
  standalone: true,
  imports: [FormsModule, JsonResultComponent, OverrideFieldsComponent, CameraPreviewComponent],
  template: `
    <section>
      <h2>Challenge-response liveness (two-step)</h2>

      <div class="challenge__row">
        <h3>Camera</h3>
        @if (!stream()) {
          <button type="button" (click)="startCamera()">Start camera</button>
          <!-- Rendered on the no-stream side of the guard deliberately: a
               failed start() never sets the stream signal, so anything written in
               the later branches (including <app-camera-preview>'s own
               insecure-context banner) can never be reached by a user whose
               camera failed to start. This is where they are standing. -->
          @if (cameraError()) {
            <p class="challenge__camera-error">{{ cameraError() }}</p>
          }
        } @else if (stepIndex() < STEP_ORDER.length) {
          <app-camera-preview [stream]="stream()" [ovalHeightFraction]="currentOvalFraction()" />
          <div>
            <p class="challenge__prompt">
              Step {{ stepIndex() + 1 }} of {{ STEP_ORDER.length }}: {{ currentChallenge() }}.
              @if (currentChallenge() === 'fit_oval') {
                Fit your face to the oval at a comfortable distance.
              } @else {
                Move closer, filling the larger oval.
              }
            </p>
            <button type="button" (click)="captureStep()">Capture step</button>
            <button type="button" (click)="abandon()">Stop camera</button>
          </div>
        } @else {
          <p>Both steps captured. Ready to submit.</p>
          <button type="button" (click)="abandon()">Stop camera</button>
        }
      </div>

      <div class="challenge__row">
        <h3>Captured steps: {{ steps().length }} / {{ STEP_ORDER.length }}</h3>
        @if (steps().length > 0) {
          <ul>
            @for (step of steps(); track step.challenge) {
              <li>{{ step.challenge }}</li>
            }
          </ul>
          <!-- Clears every captured step at once and deliberately leaves the
               camera running: this is the retry path a rejected user takes,
               and restarting the camera here could hand back a different
               resolution, shifting the absolute bbox pixels cross_step
               .scale_growth compares (Review Focus 3). There is no partial
               per-step removal: removing one step of a full pair would leave
               stepIndex() pointing at the wrong challenge and append a
               duplicate label, which the server rejects as a malformed
               request. -->
          <button type="button" (click)="resetSteps()">Start over (keep camera on)</button>
        }
      </div>

      <app-override-fields [overrides]="overrides" [includeMatchThreshold]="false" />

      <div class="challenge__row">
        <h3>Challenge-only overrides (leave blank to use server defaults)</h3>
        <label>
          center_tolerance
          <input type="number" name="center_tolerance" [(ngModel)]="centerTolerance" />
        </label>
        <label>
          fill_ratio_far_min
          <input type="number" name="fill_ratio_far_min" [(ngModel)]="fillRatioFarMin" />
        </label>
        <label>
          fill_ratio_far_max
          <input type="number" name="fill_ratio_far_max" [(ngModel)]="fillRatioFarMax" />
        </label>
        <label>
          fill_ratio_near_min
          <input type="number" name="fill_ratio_near_min" [(ngModel)]="fillRatioNearMin" />
        </label>
        <label>
          fill_ratio_near_max
          <input type="number" name="fill_ratio_near_max" [(ngModel)]="fillRatioNearMax" />
        </label>
        <label>
          min_scale_growth
          <input type="number" name="min_scale_growth" [(ngModel)]="minScaleGrowth" />
        </label>
        <label>
          min_distance
          <input type="number" name="min_distance" [(ngModel)]="minDistance" />
        </label>
        <label>
          same_subject_max_distance
          <input
            type="number"
            name="same_subject_max_distance"
            [(ngModel)]="sameSubjectMaxDistance"
          />
        </label>
      </div>

      <div class="challenge__row">
        <button
          type="button"
          [disabled]="submitting() || steps().length !== STEP_ORDER.length"
          (click)="submit()"
        >
          {{ submitting() ? 'Checking…' : 'Submit challenge' }}
        </button>

        @if (serverFault()) {
          <!-- Copy sourced from coachingFor, not hand-rolled: coaching.ts's
               liveness_ready row already owns this wording (quoted from
               docs/CLIENT_API.md) and carries serverFault: true. Duplicating
               it here would let the panel drift from the doc. What this
               branch shows is unchanged — on a 503 the model never loaded,
               so there are no measurements to display. -->
          <div class="challenge__server-fault">
            <p class="challenge__heading">
              {{ serverFaultEntry()!.title }} (HTTP {{ error()?.status }})
            </p>
            <p>{{ serverFaultEntry()!.advice }}</p>
          </div>
        } @else {
          @if (coachingTitle()) {
            <div class="challenge__coaching">
              <p class="challenge__heading">{{ coachingTitle() }}</p>
              <p>{{ coachingAdvice() }}</p>
            </div>
          }

          @if (stepStates().length > 0) {
            <table class="challenge__steps-table">
              <thead>
                <tr>
                  <th>step</th>
                  <th>state</th>
                  <th>min_side_px</th>
                  <th>blur_variance</th>
                  <th>brightness</th>
                  <th>center_offset</th>
                  <th>fill_ratio</th>
                  <th>liveness_score</th>
                </tr>
              </thead>
              <tbody>
                @for (row of stepStates(); track row.challenge) {
                  <tr>
                    <td>{{ row.challenge }}</td>
                    <td>{{ row.state === 'not-attempted' ? 'not attempted' : row.state }}</td>
                    <td>{{ fmt(row.result?.measurements?.min_side_px) }}</td>
                    <td>{{ fmt(row.result?.measurements?.blur_variance) }}</td>
                    <td>{{ fmt(row.result?.measurements?.brightness) }}</td>
                    <td>{{ fmt(row.result?.measurements?.center_offset) }}</td>
                    <td>{{ fmt(row.result?.measurements?.fill_ratio) }}</td>
                    <td>{{ fmt(row.result?.measurements?.liveness_score) }}</td>
                  </tr>
                }
              </tbody>
            </table>
          }

          @if (result()) {
            <!-- Rendered straight from the server's field. The server's
                 aggregation (currently the minimum of the per-step scores)
                 is its business; recomputing it here would silently
                 disagree the moment that changes. -->
            <p>
              liveness_score:
              <span class="challenge__liveness-score">{{ result()!.liveness_score }}</span>
            </p>
            <p>
              cross_step.scale_growth: {{ fmt(result()!.cross_step.scale_growth) }},
              cross_step.inter_frame_distance:
              {{ fmt(result()!.cross_step.inter_frame_distance) }}
            </p>
          }

          <app-json-result [result]="result()" [error]="error()" />
        }
      </div>
    </section>
  `,
  styles: `
    .challenge__prompt {
      font-weight: bold;
    }
    .challenge__server-fault {
      border: 1px solid #c00;
      padding: 0.5rem;
    }
    .challenge__camera-error {
      color: #c00;
      border: 1px solid #c00;
      padding: 0.5rem;
    }
    .challenge__coaching {
      border: 1px solid #999;
      padding: 0.5rem;
    }
    .challenge__steps-table {
      border-collapse: collapse;
    }
    .challenge__steps-table th,
    .challenge__steps-table td {
      border: 1px solid #ccc;
      padding: 0.25rem 0.5rem;
    }
  `,
})
export class ChallengeComponent implements OnDestroy {
  readonly camera = inject(CameraService);

  readonly STEP_ORDER = STEP_ORDER;

  overrides: Overrides = createEmptyOverrides();
  centerTolerance: number | null = null;
  fillRatioFarMin: number | null = null;
  fillRatioFarMax: number | null = null;
  fillRatioNearMin: number | null = null;
  fillRatioNearMax: number | null = null;
  minScaleGrowth: number | null = null;
  minDistance: number | null = null;
  sameSubjectMaxDistance: number | null = null;

  readonly stream = signal<MediaStream | null>(null);
  readonly steps = signal<ChallengeStep[]>([]);

  /** Why a signal and not a plain property: it is written from the catch of
   * an `async` method, i.e. after an `await`, and this app is zoneless. */
  readonly cameraError = signal<string | null>(null);

  readonly result = signal<ChallengeLivenessResponse | null>(null);
  readonly error = signal<NormalisedError | null>(null);
  readonly serverFault = signal(false);
  readonly submitting = signal(false);

  constructor(private readonly api: FaceIdApiService) {}

  ngOnDestroy(): void {
    // A MediaStream holds the physical camera; stop it on destroy (not
    // only on an explicit button press) so a user who abandons this
    // two-step wizard partway through — the normal case — never leaves
    // the camera light on. Captured step images held in the `steps`
    // signal are released with the component; nothing persists them.
    this.camera.stop();
  }

  stepIndex(): number {
    return this.steps().length;
  }

  currentChallenge(): ChallengeName | null {
    return STEP_ORDER[this.stepIndex()] ?? null;
  }

  currentOvalFraction(): number | null {
    const challenge = this.currentChallenge();
    return challenge ? OVAL_FRACTION[challenge] : null;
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

  captureStep(): void {
    const challenge = this.currentChallenge();
    if (!challenge) {
      return;
    }
    const image = this.camera.captureFrame();
    this.steps.update((steps) => [...steps, { challenge, image_base64: image }]);
  }

  /**
   * Clear every captured step at once, leaving the live camera session
   * untouched — the retry path after a rejection.
   *
   * Deliberately all-or-nothing. There is no per-step removal: because
   * `stepIndex()` is derived from `steps().length`, dropping one step of a
   * full pair would leave the next capture labelled with the challenge
   * that was just removed only when it happened to be the last one, and
   * otherwise append a duplicate label — the server's step-order
   * validator rejects both as a malformed request, which surfaces to the
   * user as an unexplainable client-bug 422.
   *
   * It must not stop the camera. `CameraService` computes capture
   * dimensions once per `start()`, so a stop/start here could hand back a
   * different resolution and shift the absolute bbox pixels that
   * `cross_step.scale_growth` compares — reintroducing the exact defect
   * this panel owns (Review Focus 3) on the retry path. Leaving the flow
   * entirely is `abandon()`'s job, not this method's.
   */
  resetSteps(): void {
    this.steps.set([]);
  }

  /** Stop the camera and reset the wizard — the explicit "Stop camera"
   * button path, in addition to ngOnDestroy covering the abandon-by-
   * navigation path. Unlike `resetSteps()`, this ends the session. */
  abandon(): void {
    this.camera.stop();
    this.stream.set(null);
    this.steps.set([]);
  }

  fmt(value: number | null | undefined): string {
    // Every field of StepMeasurements is nullable; render null/undefined
    // as something a reader can distinguish from a real zero.
    return value === null || value === undefined ? '—' : String(value);
  }

  /** Three-state step table driven off the response/error's `steps[]`
   * contents, not off a count or index assumption: a step absent from the
   * array was never reached (the server stops at the first failure), and
   * that is distinct from a step present with `ok: false`. */
  stepStates(): StepStateRow[] {
    const resultSteps = this.result()?.steps;
    const err = this.error();
    const errorSteps = err && err.kind === 'challenge' ? err.steps : null;
    const reported = resultSteps ?? errorSteps;

    if (!reported) {
      return [];
    }

    return STEP_ORDER.map((challenge) => {
      const found = reported.find((s) => s.challenge === challenge) ?? null;
      const state: StepState = found === null ? 'not-attempted' : found.ok ? 'ok' : 'failed';
      return { challenge, state, result: found };
    });
  }

  coachingTitle(): string | null {
    const err = this.error();
    if (!err || err.kind !== 'challenge' || !err.failedCheck) {
      return null;
    }
    return coachingFor(err.failedCheck).title;
  }

  coachingAdvice(): string | null {
    const err = this.error();
    if (!err || err.kind !== 'challenge' || !err.failedCheck) {
      return null;
    }
    return coachingFor(err.failedCheck).advice;
  }

  /**
   * The coaching entry backing the server-fault banner, so that copy comes
   * from `coaching.ts` (which quotes docs/CLIENT_API.md) rather than being
   * hand-rolled here and left free to drift.
   *
   * A 503 from this endpoint always carries `failed_check` ending in
   * `liveness_ready`; the `'liveness_ready'` fallback covers the
   * defensive case of a 503 whose body is not the enriched shape, so the
   * banner never renders empty.
   */
  serverFaultEntry(): CoachingEntry | null {
    if (!this.serverFault()) {
      return null;
    }
    const err = this.error();
    const failedCheck =
      err && err.kind === 'challenge' && err.failedCheck ? err.failedCheck : 'liveness_ready';
    return coachingFor(failedCheck);
  }

  submit(): void {
    // In-flight guard, enforced here and not only via the button's
    // disabled attribute: a disabled attribute is not a guard if anything
    // else can invoke this handler. Without it a double-click sends two
    // full two-frame biometric payloads, and the second response can land
    // after the first and overwrite an already-rendered verdict with a
    // stale one.
    if (this.submitting()) {
      return;
    }

    if (this.steps().length !== STEP_ORDER.length) {
      return;
    }

    this.result.set(null);
    this.error.set(null);
    this.serverFault.set(false);
    this.submitting.set(true);

    const req: ChallengeLivenessRequest = {
      steps: this.steps(),
      blur_min_variance: this.overrides.blur_min_variance,
      brightness_min: this.overrides.brightness_min,
      brightness_max: this.overrides.brightness_max,
      min_side_px: this.overrides.min_side_px,
      liveness_threshold: this.overrides.liveness_threshold,
      center_tolerance: this.centerTolerance,
      fill_ratio_far_min: this.fillRatioFarMin,
      fill_ratio_far_max: this.fillRatioFarMax,
      fill_ratio_near_min: this.fillRatioNearMin,
      fill_ratio_near_max: this.fillRatioNearMax,
      min_scale_growth: this.minScaleGrowth,
      min_distance: this.minDistance,
      same_subject_max_distance: this.sameSubjectMaxDistance,
    };

    this.api.challenge(req).subscribe({
      next: (res) => {
        this.submitting.set(false);
        this.result.set(res);
        // Steps have served their purpose; drop them rather than let them
        // outlive the request they were captured for.
        this.steps.set([]);
      },
      error: (err: HttpErrorResponse) => {
        // Cleared on the error path too: a failed request must not leave
        // the panel permanently unable to submit again.
        this.submitting.set(false);
        const normalised = normaliseError(err);
        // A 503 here carries the same enriched challenge body as a 422
        // (failed_check present) but means "server not ready" rather than
        // "user failed" — a configuration problem with no user-side
        // recourse. The authority on "whose fault is this" is the coaching
        // table's `serverFault` flag, not the HTTP status; the status is
        // kept as a fallback for a 503 whose body is not the enriched
        // shape and therefore names no check to look up.
        const flaggedServerFault =
          normalised.kind === 'challenge' &&
          !!normalised.failedCheck &&
          coachingFor(normalised.failedCheck).serverFault;
        this.serverFault.set(flaggedServerFault || err.status === 503);
        this.error.set(normalised);
      },
    });
  }
}
