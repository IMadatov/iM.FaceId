import { coachingFor } from './coaching';

describe('coachingFor', () => {
  it('maps fit_oval.fill_ratio to distance advice', () => {
    const entry = coachingFor('fit_oval.fill_ratio');

    expect(entry.serverFault).toBe(false);
    expect(entry.advice).toContain('detail');
    expect(entry.advice.toLowerCase()).toContain('far');
    expect(entry.advice.toLowerCase()).toContain('close');
  });

  it('flags <step>.liveness_ready as serverFault', () => {
    expect(coachingFor('approach.liveness_ready').serverFault).toBe(true);
  });

  it('names the liveness model download script in liveness_ready advice', () => {
    const entry = coachingFor('fit_oval.liveness_ready');

    expect(entry.advice).toContain('scripts/download_liveness_model.py');
  });

  it('maps cross_step.same_subject', () => {
    const entry = coachingFor('cross_step.same_subject');

    expect(entry.serverFault).toBe(false);
    expect(entry.advice.toLowerCase()).toContain('different people');
  });

  it('maps <step>.face_detection to the Uzbek "no face" copy', () => {
    const entry = coachingFor('fit_oval.face_detection');

    expect(entry.advice).toBe("Yuzingiz ko'rinmayapti.");
    expect(entry.serverFault).toBe(false);
  });

  it('maps <step>.min_side to the Uzbek "move closer" copy', () => {
    expect(coachingFor('approach.min_side').advice).toBe(
      'Kameraga yaqinlashing.',
    );
  });

  it('maps <step>.blur to the Uzbek "hold still" copy', () => {
    expect(coachingFor('fit_oval.blur').advice).toBe(
      'Telefonni harakatsiz ushlang.',
    );
  });

  it('maps <step>.brightness_min to the Uzbek "brighter" copy', () => {
    expect(coachingFor('fit_oval.brightness_min').advice).toBe(
      "Yorug'roq joyga o'ting.",
    );
  });

  it('maps <step>.brightness_max to the Uzbek "too bright" copy', () => {
    expect(coachingFor('fit_oval.brightness_max').advice).toBe(
      "Yorug'lik to'g'ridan tushmasin.",
    );
  });

  it('maps <step>.centered to the Uzbek "centre your face" copy', () => {
    expect(coachingFor('approach.centered').advice).toBe(
      "Yuzingizni o'rtaga joylashtiring.",
    );
  });

  it('maps cross_step.scale_growth', () => {
    const entry = coachingFor('cross_step.scale_growth');

    expect(entry.serverFault).toBe(false);
    expect(entry.advice).toBe('Yaqinlashing.');
  });

  it('maps cross_step.inter_frame_distance', () => {
    const entry = coachingFor('cross_step.inter_frame_distance');

    expect(entry.serverFault).toBe(false);
  });

  it('maps <step>.liveness_score', () => {
    const entry = coachingFor('fit_oval.liveness_score');

    expect(entry.serverFault).toBe(false);
  });

  it('maps <step>.face_crop', () => {
    const entry = coachingFor('approach.face_crop');

    expect(entry.serverFault).toBe(false);
  });

  it('returns a generic entry for an unknown failed_check rather than undefined', () => {
    const entry = coachingFor('some_unknown_key');

    expect(entry).toBeDefined();
    expect(entry.serverFault).toBe(false);
    expect(typeof entry.title).toBe('string');
    expect(typeof entry.advice).toBe('string');
    expect(entry.advice.length).toBeGreaterThan(0);
    // The raw key must never be surfaced as user-facing copy.
    expect(entry.advice).not.toContain('some_unknown_key');
    expect(entry.title).not.toContain('some_unknown_key');
  });
});
