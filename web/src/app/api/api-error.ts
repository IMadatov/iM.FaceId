import { HttpErrorResponse } from '@angular/common/http';

import type { CrossStepMeasurements, StepResult } from './models';

/**
 * The three shapes an error body from this API can take, discriminated by
 * structure rather than by HTTP status (a challenge rejection and a
 * malformed request can both arrive as 422).
 */
export type NormalisedError =
  | { kind: 'message'; status: number; detail: string }
  | {
      kind: 'validation';
      status: number;
      errors: { type: string; loc: (string | number)[]; msg: string }[];
    }
  | {
      kind: 'challenge';
      status: number;
      detail: string;
      failedCheck: string | null;
      steps: StepResult[];
      crossStep: CrossStepMeasurements | null;
    };

/**
 * Turn an HttpErrorResponse into a NormalisedError a panel can render.
 *
 * Discrimination order matters: a challenge rejection also carries a
 * string `detail`, so `failed_check` must be checked before `detail`'s
 * type, or a challenge rejection would be misread as a plain message.
 *
 *   1. body has `failed_check` -> challenge
 *   2. body.detail is an array  -> validation (pydantic error list)
 *   3. body.detail is a string  -> message
 *   4. anything else            -> message, synthesised from status/statusText
 */
export function normaliseError(err: HttpErrorResponse): NormalisedError {
  const body: unknown = err.error;

  if (isRecord(body) && 'failed_check' in body) {
    const failedCheck = body['failed_check'];
    return {
      kind: 'challenge',
      status: err.status,
      detail: typeof body['detail'] === 'string' ? body['detail'] : '',
      failedCheck: typeof failedCheck === 'string' ? failedCheck : null,
      steps: Array.isArray(body['steps']) ? (body['steps'] as StepResult[]) : [],
      crossStep: isRecord(body['cross_step'])
        ? (body['cross_step'] as unknown as CrossStepMeasurements)
        : null,
    };
  }

  if (isRecord(body) && Array.isArray(body['detail'])) {
    return {
      kind: 'validation',
      status: err.status,
      errors: body['detail'] as {
        type: string;
        loc: (string | number)[];
        msg: string;
      }[],
    };
  }

  if (isRecord(body) && typeof body['detail'] === 'string') {
    return {
      kind: 'message',
      status: err.status,
      detail: body['detail'],
    };
  }

  return {
    kind: 'message',
    status: err.status,
    detail: err.statusText || `HTTP ${err.status}`,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}
