/**
 * Coaching copy for challenge-liveness `failed_check` values.
 *
 * Keyed by the suffix after the step prefix (`<step>.` or `cross_step.` is
 * stripped by the caller via `coachingFor`), exactly as tabulated in
 * docs/CLIENT_API.md. `advice` is the real client-facing copy: the Uzbek
 * strings are quoted verbatim from that table; the other rows describe the
 * condition in English because the table itself gives no Uzbek copy for
 * them. `title` is always English.
 *
 * Thresholds and pass/fail bands live on the server. This table only maps
 * a reason key the server already decided on to display copy — it never
 * re-derives or second-guesses the decision.
 */
export interface CoachingEntry {
  title: string;
  advice: string;
  serverFault: boolean;
}

const GENERIC_ENTRY: CoachingEntry = {
  title: 'Could not complete the check',
  advice: 'Something went wrong during this check. Please try again.',
  serverFault: false,
};

const COACHING_TABLE: Record<string, CoachingEntry> = {
  face_detection: {
    title: 'No face detected',
    advice: "Yuzingiz ko'rinmayapti.",
    serverFault: false,
  },
  min_side: {
    title: 'Face too small',
    advice: 'Kameraga yaqinlashing.',
    serverFault: false,
  },
  face_crop: {
    title: 'Could not crop the face',
    advice:
      'Degenerate crop — a server-side anomaly; retake.',
    serverFault: false,
  },
  blur: {
    title: 'Image too blurry',
    advice: 'Telefonni harakatsiz ushlang.',
    serverFault: false,
  },
  brightness_min: {
    title: 'Too dark',
    advice: "Yorug'roq joyga o'ting.",
    serverFault: false,
  },
  brightness_max: {
    title: 'Too bright',
    advice: "Yorug'lik to'g'ridan tushmasin.",
    serverFault: false,
  },
  centered: {
    title: 'Face not centred',
    advice: "Yuzingizni o'rtaga joylashtiring.",
    serverFault: false,
  },
  fill_ratio: {
    title: 'Wrong distance from the camera',
    advice:
      "Wrong distance — read detail for which way: \"face too far\" vs \"face too close\".",
    serverFault: false,
  },
  liveness_ready: {
    title: 'Liveness check unavailable',
    advice:
      'Liveness model not loaded on the server. Not the user\'s fault — ' +
      'an operator needs to run scripts/download_liveness_model.py.',
    serverFault: true,
  },
  liveness_score: {
    title: 'Liveness check failed',
    advice: 'Looks like a photo or a screen.',
    serverFault: false,
  },
  'cross_step.scale_growth': {
    title: 'Did not move closer',
    advice: 'Yaqinlashing.',
    serverFault: false,
  },
  'cross_step.inter_frame_distance': {
    title: 'Frames too similar',
    advice:
      'The two frames are near-identical — a still image replayed.',
    serverFault: false,
  },
  'cross_step.same_subject': {
    title: 'Different people detected',
    advice: 'The two frames are different people.',
    serverFault: false,
  },
};

/**
 * Look up coaching copy for a `failed_check` value such as
 * `fit_oval.fill_ratio` or `cross_step.same_subject`.
 *
 * `<step>.<key>` keys are looked up by `<key>` alone (the step prefix,
 * `fit_oval` or `approach`, does not change the copy). `cross_step.<key>`
 * keys are looked up by the full `cross_step.<key>` string, since those
 * are already distinct entries in the table above. Unknown keys return a
 * generic English entry rather than the raw key or `undefined`.
 */
export function coachingFor(failedCheck: string): CoachingEntry {
  if (failedCheck.startsWith('cross_step.')) {
    return COACHING_TABLE[failedCheck] ?? GENERIC_ENTRY;
  }

  const dot = failedCheck.indexOf('.');
  const key = dot === -1 ? failedCheck : failedCheck.slice(dot + 1);
  return COACHING_TABLE[key] ?? GENERIC_ENTRY;
}
