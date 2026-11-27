import { HttpErrorResponse } from '@angular/common/http';

import { normaliseError } from './api-error';

describe('normaliseError', () => {
  it('treats a string detail as a message error', () => {
    const err = new HttpErrorResponse({
      status: 404,
      statusText: 'Not Found',
      error: { detail: 'no face detected' },
    });

    const result = normaliseError(err);

    expect(result).toEqual({
      kind: 'message',
      status: 404,
      detail: 'no face detected',
    });
  });

  it('treats an array detail as a validation error', () => {
    const err = new HttpErrorResponse({
      status: 422,
      statusText: 'Unprocessable Entity',
      error: {
        detail: [
          { type: 'value_error', loc: ['body'], msg: 'bad steps order' },
        ],
      },
    });

    const result = normaliseError(err);

    expect(result).toEqual({
      kind: 'validation',
      status: 422,
      errors: [{ type: 'value_error', loc: ['body'], msg: 'bad steps order' }],
    });
  });

  it('treats a body with failed_check as a challenge rejection', () => {
    const err = new HttpErrorResponse({
      status: 422,
      statusText: 'Unprocessable Entity',
      error: {
        detail: 'face framing failed: face too far (fill_ratio=0.210 < 0.300)',
        failed_check: 'fit_oval.fill_ratio',
        steps: [
          {
            challenge: 'fit_oval',
            ok: false,
            measurements: {
              min_side_px: null,
              blur_variance: null,
              brightness: null,
              center_offset: null,
              fill_ratio: 0.21,
              liveness_score: null,
            },
          },
        ],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
    });

    const result = normaliseError(err);

    expect(result).toEqual({
      kind: 'challenge',
      status: 422,
      detail: 'face framing failed: face too far (fill_ratio=0.210 < 0.300)',
      failedCheck: 'fit_oval.fill_ratio',
      steps: [
        {
          challenge: 'fit_oval',
          ok: false,
          measurements: {
            min_side_px: null,
            blur_variance: null,
            brightness: null,
            center_offset: null,
            fill_ratio: 0.21,
            liveness_score: null,
          },
        },
      ],
      crossStep: { scale_growth: null, inter_frame_distance: null },
    });
  });

  it('classifies 400 with no failed_check as a message error, not a challenge one', () => {
    const err = new HttpErrorResponse({
      status: 400,
      statusText: 'Bad Request',
      error: { detail: 'fit_oval: invalid image_base64' },
    });

    const result = normaliseError(err);

    expect(result).toEqual({
      kind: 'message',
      status: 400,
      detail: 'fit_oval: invalid image_base64',
    });
  });

  it('survives a body that is not JSON at all', () => {
    // A proxy/gateway returning an HTML error page: Angular's HttpClient
    // hands this back as a string in `error`, not a parsed object.
    const err = new HttpErrorResponse({
      status: 502,
      statusText: 'Bad Gateway',
      error: '<html><body>502 Bad Gateway</body></html>',
    });

    const result = normaliseError(err);

    expect(result).toEqual({
      kind: 'message',
      status: 502,
      detail: 'Bad Gateway',
    });
  });

  it('does not misread a challenge rejection as a message error because its detail is a string', () => {
    const err = new HttpErrorResponse({
      status: 422,
      statusText: 'Unprocessable Entity',
      error: {
        detail: 'liveness model not loaded',
        failed_check: 'approach.liveness_ready',
        steps: [],
        cross_step: { scale_growth: null, inter_frame_distance: null },
      },
    });

    const result = normaliseError(err);

    expect(result.kind).toBe('challenge');
  });
});
