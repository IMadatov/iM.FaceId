import { Component, input } from '@angular/core';
import { JsonPipe } from '@angular/common';

import type { NormalisedError } from '../api/api-error';

/**
 * Renders the outcome of a panel operation: either a successful JSON
 * result, or a NormalisedError rendered per its `kind`.
 *
 * This component only renders — it never fetches. Panels own the fetch
 * and pass in whichever of `result` / `error` applies.
 *
 * Uses signal-based inputs rather than the `@Input()` decorator: this app
 * is zoneless (no zone.js dependency), and signal inputs are what make a
 * late update to a plain object input (e.g. a result that only exists
 * after the parent's subscribe callback fires) actually reach the view
 * on the next `detectChanges()`/tick.
 */
@Component({
  selector: 'app-json-result',
  standalone: true,
  template: `
    @if (error()) {
      <div class="json-result json-result--error">
        @if (error()!.kind === 'validation') {
          <p class="json-result__heading">
            Validation error (HTTP {{ error()!.status }})
          </p>
          <ul class="json-result__validation-list">
            @for (item of asValidation(error()).errors; track $index) {
              <li><code>{{ item.loc.join('.') }}</code>: {{ item.msg }}</li>
            }
          </ul>
        } @else if (error()!.kind === 'challenge') {
          <p class="json-result__heading">
            Challenge rejected (HTTP {{ error()!.status }}){{
              asChallenge(error()).failedCheck
                ? ' — ' + asChallenge(error()).failedCheck
                : ''
            }}
          </p>
          <p>{{ asChallenge(error()).detail }}</p>
        } @else {
          <p class="json-result__heading">Error (HTTP {{ error()!.status }})</p>
          <p>{{ asMessage(error()).detail }}</p>
        }
      </div>
    } @else if (result() !== null && result() !== undefined) {
      <pre class="json-result json-result--success">{{ result() | json }}</pre>
    }
  `,
  imports: [JsonPipe],
})
export class JsonResultComponent {
  readonly result = input<unknown | null>(null);
  readonly error = input<NormalisedError | null>(null);

  protected asValidation(err: NormalisedError | null) {
    return err as Extract<NormalisedError, { kind: 'validation' }>;
  }

  protected asChallenge(err: NormalisedError | null) {
    return err as Extract<NormalisedError, { kind: 'challenge' }>;
  }

  protected asMessage(err: NormalisedError | null) {
    return err as Extract<NormalisedError, { kind: 'message' }>;
  }
}
