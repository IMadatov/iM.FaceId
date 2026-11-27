import { Component, Input } from '@angular/core';
import { FormsModule } from '@angular/forms';

/**
 * The six optional server-side override fields shared by every image-quality
 * gated request, plus the match-threshold override used by verify-style
 * endpoints. Every value starts and stays `null` — the wire signal for
 * "use the server default" — until the user explicitly edits that field.
 * Never populate a client-side default here.
 */
export interface Overrides {
  blur_min_variance: number | null;
  brightness_min: number | null;
  brightness_max: number | null;
  min_side_px: number | null;
  liveness_threshold: number | null;
  match_threshold: number | null;
}

export function createEmptyOverrides(): Overrides {
  return {
    blur_min_variance: null,
    brightness_min: null,
    brightness_max: null,
    min_side_px: null,
    liveness_threshold: null,
    match_threshold: null,
  };
}

/**
 * Shared override sub-form reused by the faces, matching, liveness and
 * challenge panels. Two-way binds a single `overrides` model object.
 * `includeMatchThreshold` controls whether the match_threshold field is
 * rendered at all (it only applies to verify-style endpoints) — the key
 * still exists on the model object regardless, callers that don't need it
 * simply never populate or send it.
 */
@Component({
  selector: 'app-override-fields',
  standalone: true,
  imports: [FormsModule],
  template: `
    <fieldset class="override-fields">
      <legend>Overrides (leave blank to use server defaults)</legend>

      <label>
        blur_min_variance
        <input
          type="number"
          name="blur_min_variance"
          [(ngModel)]="overrides.blur_min_variance"
        />
      </label>

      <label>
        brightness_min
        <input
          type="number"
          name="brightness_min"
          [(ngModel)]="overrides.brightness_min"
        />
      </label>

      <label>
        brightness_max
        <input
          type="number"
          name="brightness_max"
          [(ngModel)]="overrides.brightness_max"
        />
      </label>

      <label>
        min_side_px
        <input type="number" name="min_side_px" [(ngModel)]="overrides.min_side_px" />
      </label>

      <label>
        liveness_threshold
        <input
          type="number"
          name="liveness_threshold"
          [(ngModel)]="overrides.liveness_threshold"
        />
      </label>

      @if (includeMatchThreshold) {
        <label>
          match_threshold
          <input
            type="number"
            name="match_threshold"
            [(ngModel)]="overrides.match_threshold"
          />
        </label>
      }
    </fieldset>
  `,
})
export class OverrideFieldsComponent {
  @Input() overrides: Overrides = createEmptyOverrides();
  @Input() includeMatchThreshold = false;
}
