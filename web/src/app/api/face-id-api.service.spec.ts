import { TestBed } from '@angular/core/testing';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { FaceIdApiService } from './face-id-api.service';
import type { ChallengeStep } from './models';

describe('FaceIdApiService', () => {
  let service: FaceIdApiService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    service = TestBed.inject(FaceIdApiService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('posts enroll to /v1/faces and returns face_id', () => {
    service
      .enroll({
        image_base64: 'abc',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
      })
      .subscribe((res) => {
        expect(res.face_id).toBe('face-1');
      });

    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.method).toBe('POST');
    req.flush({ face_id: 'face-1', liveness_score: null });
  });

  it('sends explicit nulls for unset override fields', () => {
    service
      .enroll({
        image_base64: 'abc',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
      })
      .subscribe();

    const req = httpMock.expectOne('/v1/faces');
    // body must contain blur_min_variance: null — not absent, not a client default
    expect(req.request.body.blur_min_variance).toBeNull();
    expect('blur_min_variance' in req.request.body).toBe(true);
    expect(req.request.body.brightness_min).toBeNull();
    expect(req.request.body.brightness_max).toBeNull();
    expect(req.request.body.min_side_px).toBeNull();
    expect(req.request.body.liveness_threshold).toBeNull();
    req.flush({ face_id: 'face-1', liveness_score: null });
  });

  it('puts update to /v1/faces/{id}', () => {
    service
      .update('face-1', {
        image_base64: 'abc',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
      })
      .subscribe((res) => {
        expect(res.face_id).toBe('face-1');
      });

    const req = httpMock.expectOne('/v1/faces/face-1');
    expect(req.request.method).toBe('PUT');
    req.flush({ face_id: 'face-1', updated: true, liveness_score: null });
  });

  it('posts verify to /v1/faces/{id}/verify', () => {
    service
      .verify('face-1', {
        image_base64: 'abc',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
        match_threshold: null,
      })
      .subscribe((res) => {
        expect(res.match).toBe(true);
      });

    const req = httpMock.expectOne('/v1/faces/face-1/verify');
    expect(req.request.method).toBe('POST');
    req.flush({
      face_id: 'face-1',
      match: true,
      score: 0.9,
      threshold: 0.5,
      liveness_score: null,
    });
  });

  it('deletes all via DELETE /v1/faces with no body', () => {
    service.clearAll().subscribe((res) => {
      expect(res.cleared).toBe(true);
    });

    const req = httpMock.expectOne('/v1/faces');
    expect(req.request.method).toBe('DELETE');
    expect(req.request.body).toBeNull();
    req.flush({ cleared: true, deleted_count: 3 });
  });

  it('gets rebuild status from /v1/faces/groups/rebuild/{run_id}', () => {
    service.rebuildStatus('run-1').subscribe((res) => {
      expect(res.run_id).toBe('run-1');
    });

    const req = httpMock.expectOne('/v1/faces/groups/rebuild/run-1');
    expect(req.request.method).toBe('GET');
    req.flush({
      run_id: 'run-1',
      status: 'completed',
      threshold: 0.5,
      top_k: 5,
      min_size: 2,
      face_count: 10,
      group_count: 2,
      error: null,
      started_at: null,
      finished_at: null,
    });
  });

  it('posts challenge steps in fit_oval then approach order', () => {
    service
      .challenge({
        steps: [
          { challenge: 'fit_oval', image_base64: 'a' },
          { challenge: 'approach', image_base64: 'b' },
        ],
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
        center_tolerance: null,
        fill_ratio_far_min: null,
        fill_ratio_far_max: null,
        fill_ratio_near_min: null,
        fill_ratio_near_max: null,
        min_scale_growth: null,
        min_distance: null,
        same_subject_max_distance: null,
      })
      .subscribe();

    const req = httpMock.expectOne('/v1/faces/liveness/challenge');
    expect(req.request.method).toBe('POST');
    expect(req.request.body.steps.map((s: ChallengeStep) => s.challenge)).toEqual([
      'fit_oval',
      'approach',
    ]);
    req.flush({
      ok: true,
      liveness_score: 0.9,
      steps: [],
      cross_step: { scale_growth: null, inter_frame_distance: null },
    });
  });

  it('never writes image data to localStorage or sessionStorage', () => {
    const localSetSpy = vi.spyOn(window.localStorage, 'setItem');
    const sessionSetSpy = vi.spyOn(window.sessionStorage, 'setItem');

    service
      .enroll({
        image_base64: 'biometric-pii-bytes',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
      })
      .subscribe();
    httpMock
      .expectOne('/v1/faces')
      .flush({ face_id: 'face-1', liveness_score: null });

    service
      .challenge({
        steps: [
          { challenge: 'fit_oval', image_base64: 'biometric-pii-a' },
          { challenge: 'approach', image_base64: 'biometric-pii-b' },
        ],
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
        center_tolerance: null,
        fill_ratio_far_min: null,
        fill_ratio_far_max: null,
        fill_ratio_near_min: null,
        fill_ratio_near_max: null,
        min_scale_growth: null,
        min_distance: null,
        same_subject_max_distance: null,
      })
      .subscribe();
    httpMock.expectOne('/v1/faces/liveness/challenge').flush({
      ok: true,
      liveness_score: 0.9,
      steps: [],
      cross_step: { scale_growth: null, inter_frame_distance: null },
    });

    expect(localSetSpy).not.toHaveBeenCalled();
    expect(sessionSetSpy).not.toHaveBeenCalled();
  });

  it('gets health from /health', () => {
    service.health().subscribe((res) => {
      expect(res.status).toBe('ok');
    });
    const req = httpMock.expectOne('/health');
    expect(req.request.method).toBe('GET');
    req.flush({ status: 'ok', detail: null });
  });

  it('gets stats from /v1/stats', () => {
    service.stats().subscribe();
    const req = httpMock.expectOne('/v1/stats');
    expect(req.request.method).toBe('GET');
    req.flush({ faces_count: 1, store_ok: true, pipeline_ok: true });
  });

  it('gets count from /v1/faces/count', () => {
    service.count().subscribe();
    const req = httpMock.expectOne('/v1/faces/count');
    expect(req.request.method).toBe('GET');
    req.flush({ count: 1 });
  });

  it('posts check to /v1/faces/check', () => {
    service
      .check({
        image_base64: 'abc',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
      })
      .subscribe();
    const req = httpMock.expectOne('/v1/faces/check');
    expect(req.request.method).toBe('POST');
    req.flush({ ok: true, liveness_score: null });
  });

  it('gets exists from /v1/faces/{id}', () => {
    service.exists('face-1').subscribe();
    const req = httpMock.expectOne('/v1/faces/face-1');
    expect(req.request.method).toBe('GET');
    req.flush({ face_id: 'face-1', exists: true });
  });

  it('deletes one face via DELETE /v1/faces/{id}', () => {
    service.delete('face-1').subscribe();
    const req = httpMock.expectOne('/v1/faces/face-1');
    expect(req.request.method).toBe('DELETE');
    req.flush({ face_id: 'face-1', deleted: true });
  });

  it('posts list to /v1/faces/list', () => {
    service.list({ limit: null, offset: 0 }).subscribe();
    const req = httpMock.expectOne('/v1/faces/list');
    expect(req.request.method).toBe('POST');
    expect(req.request.body.limit).toBeNull();
    req.flush({ face_ids: [], total: 0, limit: 10, offset: 0 });
  });

  it('posts search to /v1/faces/search', () => {
    service
      .search({
        image_base64: 'abc',
        liveness: false,
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
        limit: null,
        min_score: null,
      })
      .subscribe();
    const req = httpMock.expectOne('/v1/faces/search');
    expect(req.request.method).toBe('POST');
    req.flush({ results: [], threshold: 0.5, liveness_score: null });
  });

  it('posts multi-frame liveness to /v1/faces/liveness', () => {
    service
      .multiFrameLiveness({
        images_base64: ['a', 'b'],
        blur_min_variance: null,
        brightness_min: null,
        brightness_max: null,
        min_side_px: null,
        liveness_threshold: null,
        liveness_min_distance: null,
        liveness_min_planarity: null,
        liveness_min_view_change: null,
      })
      .subscribe();
    const req = httpMock.expectOne('/v1/faces/liveness');
    expect(req.request.method).toBe('POST');
    req.flush({
      ok: true,
      liveness_score: 0.9,
      frame_count: 2,
      inter_frame_distance: 0.5,
      planarity_residual: null,
    });
  });

  it('posts rebuildGroups to /v1/faces/groups/rebuild', () => {
    service
      .rebuildGroups({ min_score: null, min_size: null, top_k: null })
      .subscribe();
    const req = httpMock.expectOne('/v1/faces/groups/rebuild');
    expect(req.request.method).toBe('POST');
    req.flush({ run_id: 'run-1', status: 'running' });
  });

  it('gets listRebuildRuns from /v1/faces/groups/rebuild', () => {
    service.listRebuildRuns().subscribe();
    const req = httpMock.expectOne('/v1/faces/groups/rebuild');
    expect(req.request.method).toBe('GET');
    req.flush({ runs: [] });
  });

  it('posts listGroups to /v1/faces/groups/list', () => {
    service.listGroups({ min_size: null }).subscribe();
    const req = httpMock.expectOne('/v1/faces/groups/list');
    expect(req.request.method).toBe('POST');
    req.flush({ threshold: 0.5, groups: [], run_id: null, built_at: null });
  });
});
