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
import type { FaceLivenessRequest, LivenessResponse } from '../../api/models';

/** Structural bound on `images_base64`: pydantic's `min_length=2` on the
 * request, and the server's hardcoded `liveness_max_frames` hint (5). This
 * is a capture-sequence constraint, not a quality threshold — unlike blur,
 * planarity, or view-change floors, a 1-frame request is malformed rather
 * than merely low-quality, so enforcing this bound locally is correct. */
const MIN_FRAMES = 2;
const MAX_FRAMES = 5;

/**
 * The named head rotation each frame in the sequence coaches, cycling
 * straight -> right -> left -> straight (then repeating if more frames are
 * captured, up to MAX_FRAMES). Each prompt names an explicit direction
 * rather than a vague "move a little": the server's view-change floor
 * (`liveness_min_view_change` default 0.025) is roughly 13 degrees of yaw,
 * and a vague prompt that only produces a few degrees of wobble scores
 * about an order of magnitude too low. A user who follows these prompts
 * literally and still fails the server's check is a UI bug, not a user
 * error.
 */
const FRAME_PROMPTS = [
  'Look straight at the camera.',
  'Turn your head to the right.',
  'Turn your head to the left.',
  'Look straight at the camera again.',
];

function promptForFrame(index: number): string {
  return FRAME_PROMPTS[index % FRAME_PROMPTS.length];
}

/**
 * Multi-frame passive liveness panel. Drives a manual wizard — the user
 * captures each frame themselves after reading the prompt for that frame;
 * there is no auto-capture, timer, or countdown.
 *
 * Camera-only: the wizard is only meaningful as a live sequence of head
 * turns, so unlike faces/matching this panel has no file-picker path and
 * therefore no `readFileAsDataUrl` call site.
 *
 * `OverrideFieldsComponent` is reused with `includeMatchThreshold` false
 * for the five fields it shares with every image-quality gated request.
 * `FaceLivenessRequest` has three liveness-only fields the shared form
 * does not carry (`liveness_min_distance`, `liveness_min_planarity`,
 * `liveness_min_view_change`); those are local number inputs here rather
 * than additions to the shared component, so the faces and matching
 * panels do not inherit dead fields.
 *
 * The shared override model always carries a `match_threshold` key (used
 * only by verify-style endpoints), so the request body is built by naming
 * each field explicitly rather than spreading the whole overrides object —
 * `FaceLivenessRequest` has no such field, and the server's
 * `extra="forbid"` would turn a stray key into a 422.
 *
 * State is signal-based throughout (zoneless app: a plain property written
 * from an HTTP subscribe callback or from captureFrame() would never
 * schedule a re-render).
 */
@Component({
  selector: 'app-liveness',
  standalone: true,
  imports: [FormsModule, JsonResultComponent, OverrideFieldsComponent, CameraPreviewComponent],
  template: `
    <section>
      <h2>Liveness (multi-frame)</h2>

      <div class="liveness__row">
        <h3>Camera</h3>
        @if (!stream()) {
          <button type="button" (click)="startCamera()">Start camera</button>
          <!-- Rendered on the no-stream side of the guard deliberately: a
               failed start() never sets the stream signal, so anything written in
               the @else branch (including <app-camera-preview>'s own
               insecure-context banner) can never be reached by a user whose
               camera failed to start. This is where they are standing. -->
          @if (cameraError()) {
            <p class="liveness__camera-error">{{ cameraError() }}</p>
          }
        } @else {
          <app-camera-preview [stream]="stream()" [ovalHeightFraction]="0.7" />
          <div>
            <p class="liveness__prompt">
              Frame {{ frames().length + 1 }} of up to {{ maxFrames }}:
              {{ currentPrompt() }}
            </p>
            <button
              type="button"
              [disabled]="frames().length >= maxFrames"
              (click)="captureFromCamera()"
            >
              Capture frame
            </button>
            <button type="button" (click)="stopCamera()">Stop camera</button>
          </div>
        }
      </div>

      <div class="liveness__row">
        <h3>Captured frames: {{ frames().length }} (need {{ minFrames }}-{{ maxFrames }})</h3>
        @if (frames().length > 0) {
          <ul>
            @for (frame of frames(); track $index) {
              <li>
                frame {{ $index + 1 }}
                <button type="button" (click)="removeFrame($index)">Remove</button>
              </li>
            }
          </ul>
        }
      </div>

      <app-override-fields [overrides]="overrides" [includeMatchThreshold]="false" />

      <div class="liveness__row">
        <h3>Liveness-only overrides (leave blank to use server defaults)</h3>
        <label>
          liveness_min_distance
          <input type="number" name="liveness_min_distance" [(ngModel)]="livenessMinDistance" />
        </label>
        <label>
          liveness_min_planarity
          <input type="number" name="liveness_min_planarity" [(ngModel)]="livenessMinPlanarity" />
        </label>
        <label>
          liveness_min_view_change
          <input
            type="number"
            name="liveness_min_view_change"
            [(ngModel)]="livenessMinViewChange"
          />
        </label>
      </div>

      <div class="liveness__row">
        <button
          type="button"
          [disabled]="submitting() || frames().length < minFrames || frames().length > maxFrames"
          (click)="submit()"
        >
          {{ submitting() ? 'Checking…' : 'Check liveness' }}
        </button>

        @if (serverFault()) {
          <div class="liveness__server-fault">
            <p class="liveness__heading">Liveness check unavailable (HTTP 503)</p>
            <p>
              The liveness model is not loaded on the server. This is not something you can fix by
              retrying — an operator needs to run
              <code>scripts/download_liveness_model.py</code> on the server.
            </p>
          </div>
        } @else {
          @if (result()) {
            <p>
              planarity_residual:
              {{
                result()!.planarity_residual === null
                  ? 'planarity check disabled (min_planarity = 0)'
                  : result()!.planarity_residual
              }}
            </p>
          }
          <app-json-result [result]="result()" [error]="error()" />
        }
      </div>
    </section>
  `,
  styles: `
    .liveness__prompt {
      font-weight: bold;
    }
    .liveness__server-fault {
      border: 1px solid #c00;
      padding: 0.5rem;
    }
    .liveness__camera-error {
      color: #c00;
      border: 1px solid #c00;
      padding: 0.5rem;
    }
  `,
})
export class LivenessComponent implements OnDestroy {
  readonly camera = inject(CameraService);

  readonly minFrames = MIN_FRAMES;
  readonly maxFrames = MAX_FRAMES;

  overrides: Overrides = createEmptyOverrides();
  livenessMinDistance: number | null = null;
  livenessMinPlanarity: number | null = null;
  livenessMinViewChange: number | null = null;

  readonly stream = signal<MediaStream | null>(null);
  readonly frames = signal<string[]>([]);

  /** Why a signal and not a plain property: it is written from the catch of
   * an `async` method, i.e. after an `await`, and this app is zoneless. */
  readonly cameraError = signal<string | null>(null);

  readonly result = signal<LivenessResponse | null>(null);
  readonly error = signal<NormalisedError | null>(null);
  readonly serverFault = signal(false);
  readonly submitting = signal(false);

  constructor(private readonly api: FaceIdApiService) {}

  ngOnDestroy(): void {
    // A MediaStream holds the physical camera; stop it on destroy (not
    // only on an explicit button press) so a user who abandons the wizard
    // partway through — the normal case for a multi-step flow — never
    // leaves the camera light on. Captured frames held in the `frames`
    // signal are released with the component; nothing persists them.
    this.camera.stop();
  }

  currentPrompt(): string {
    return promptForFrame(this.frames().length);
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
    if (this.frames().length >= this.maxFrames) {
      return;
    }
    const frame = this.camera.captureFrame();
    this.frames.update((frames) => [...frames, frame]);
  }

  removeFrame(index: number): void {
    this.frames.update((frames) => frames.filter((_, i) => i !== index));
  }

  stopCamera(): void {
    this.camera.stop();
    this.stream.set(null);
  }

  submit(): void {
    // In-flight guard, enforced here and not only via the button's
    // disabled attribute: a disabled attribute is not a guard if anything
    // else can invoke this handler. Without it a double-click sends two
    // full multi-frame biometric payloads, and the second response can
    // land after the first and overwrite an already-rendered verdict with
    // a stale one.
    if (this.submitting()) {
      return;
    }

    const frameCount = this.frames().length;
    if (frameCount < this.minFrames || frameCount > this.maxFrames) {
      return;
    }

    this.result.set(null);
    this.error.set(null);
    this.serverFault.set(false);
    this.submitting.set(true);

    const req: FaceLivenessRequest = {
      images_base64: this.frames(),
      blur_min_variance: this.overrides.blur_min_variance,
      brightness_min: this.overrides.brightness_min,
      brightness_max: this.overrides.brightness_max,
      min_side_px: this.overrides.min_side_px,
      liveness_threshold: this.overrides.liveness_threshold,
      liveness_min_distance: this.livenessMinDistance,
      liveness_min_planarity: this.livenessMinPlanarity,
      liveness_min_view_change: this.livenessMinViewChange,
    };

    this.api.multiFrameLiveness(req).subscribe({
      next: (res) => {
        this.submitting.set(false);
        this.result.set(res);
        // Frames have served their purpose; drop them rather than let
        // them outlive the request they were captured for.
        this.frames.set([]);
      },
      error: (err: HttpErrorResponse) => {
        // Cleared on the error path too: a failed request must not leave
        // the panel permanently unable to submit again.
        this.submitting.set(false);
        // A 503 here means the liveness model is not loaded on the
        // server — a configuration problem with no user-side recourse,
        // distinct from a 422 spoof verdict (the capture was processed
        // and rejected). normaliseError's 'challenge' kind does not
        // apply to this endpoint (its error bodies never carry
        // failed_check), so the two cases are distinguished directly by
        // HTTP status rather than by routing through coachingFor, which
        // is keyed on challenge failed_check values this endpoint never
        // produces.
        this.serverFault.set(err.status === 503);
        this.error.set(normaliseError(err));
      },
    });
  }
}
