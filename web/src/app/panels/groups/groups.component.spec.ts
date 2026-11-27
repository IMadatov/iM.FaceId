import { TestBed } from '@angular/core/testing';
import {
  HttpTestingController,
  provideHttpClientTesting,
} from '@angular/common/http/testing';
import { provideHttpClient } from '@angular/common/http';

import { GroupsComponent } from './groups.component';
import type {
  GroupRebuildAccepted,
  GroupRebuildListResponse,
  GroupRebuildStatus,
  GroupsResponse,
} from '../../api/models';

const POLL_INTERVAL_MS = 500;

function acceptedResponse(runId: string): GroupRebuildAccepted {
  return { run_id: runId, status: 'running' };
}

function statusResponse(
  runId: string,
  status: string,
  overrides: Partial<GroupRebuildStatus> = {},
): GroupRebuildStatus {
  return {
    run_id: runId,
    status,
    threshold: 0.4,
    top_k: 20,
    min_size: 2,
    face_count: null,
    group_count: null,
    error: null,
    started_at: null,
    finished_at: null,
    ...overrides,
  };
}

describe('GroupsComponent', () => {
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [GroupsComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('starts a rebuild and polls status until completed', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const component = fixture.componentInstance;

      component.rebuild();

      const acceptReq = httpMock.expectOne('/v1/faces/groups/rebuild');
      expect(acceptReq.request.method).toBe('POST');
      // Null contract: all three rebuild fields are present as explicit
      // null when the user never touched the inputs — never omitted.
      expect(acceptReq.request.body).toEqual({
        min_score: null,
        min_size: null,
        top_k: null,
      });
      acceptReq.flush(acceptedResponse('run-123'));

      // A 202 is "accepted", not "finished" — the accepted-status signal
      // must reflect the running state carried by the accept body, not a
      // premature "completed", and currentStatus (the full
      // GroupRebuildStatus) must not yet be populated.
      expect(component.acceptedStatus()).toBe('running');
      expect(component.currentStatus()).toBeNull();
      expect(component.polling()).toBe(true);

      // First poll tick: still running.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      const poll1 = httpMock.expectOne('/v1/faces/groups/rebuild/run-123');
      expect(poll1.request.method).toBe('GET');
      poll1.flush(statusResponse('run-123', 'running'));
      expect(component.polling()).toBe(true);

      // Second poll tick: completed, with distinguishing values that a
      // wrong implementation (e.g. one that never reads the completed
      // body) would not produce.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      const poll2 = httpMock.expectOne('/v1/faces/groups/rebuild/run-123');
      poll2.flush(
        statusResponse('run-123', 'completed', {
          face_count: 42,
          group_count: 7,
          finished_at: '2026-10-16T05:00:05',
        }),
      );

      expect(component.polling()).toBe(false);
      expect(component.currentStatus()?.status).toBe('completed');
      expect(component.currentStatus()?.face_count).toBe(42);
      expect(component.currentStatus()?.group_count).toBe(7);

      // No further poll request should be issued once stopped.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 3);
      httpMock.expectNone('/v1/faces/groups/rebuild/run-123');
    } finally {
      vi.useRealTimers();
    }
  });

  it('stops polling on failed and shows the run error', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const component = fixture.componentInstance;

      component.rebuild();
      httpMock.expectOne('/v1/faces/groups/rebuild').flush(acceptedResponse('run-err'));

      // An unrecognised status string must NOT stop the poll — only
      // 'completed' or 'failed' do. This proves the implementation does
      // not switch on an assumed-exhaustive set.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      httpMock
        .expectOne('/v1/faces/groups/rebuild/run-err')
        .flush(statusResponse('run-err', 'queued'));
      expect(component.polling()).toBe(true);

      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      httpMock
        .expectOne('/v1/faces/groups/rebuild/run-err')
        .flush(
          statusResponse('run-err', 'failed', {
            error: 'ANN index build exploded',
            finished_at: '2026-10-16T05:00:05',
          }),
        );

      expect(component.polling()).toBe(false);
      expect(component.currentStatus()?.status).toBe('failed');
      expect(component.currentStatus()?.error).toBe('ANN index build exploded');

      fixture.detectChanges();
      const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
      expect(text).toContain('ANN index build exploded');

      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 3);
      httpMock.expectNone('/v1/faces/groups/rebuild/run-err');
    } finally {
      vi.useRealTimers();
    }
  });

  it('renders a 409 as "a rebuild is already running"', () => {
    const fixture = TestBed.createComponent(GroupsComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.rebuild();
    const req = httpMock.expectOne('/v1/faces/groups/rebuild');
    req.flush(
      { detail: 'a rebuild is already running' },
      { status: 409, statusText: 'Conflict' },
    );

    expect(component.polling()).toBe(false);
    expect(component.rebuildError()?.status).toBe(409);

    fixture.detectChanges();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('a rebuild is already running');

    // The in-flight guard must be cleared on the error path so the user
    // can retry — not bricked after the first failure.
    expect(component.rebuildSubmitting()).toBe(false);
  });

  it('renders a 400 for min_size below 2 as a validation message', () => {
    const fixture = TestBed.createComponent(GroupsComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    // Deliberately not pre-validated client-side: the brief forbids a
    // client-side floor, so min_size=1 must reach the server unchanged.
    component.listMinSize = 1;
    component.listGroupsSnapshot();

    const req = httpMock.expectOne('/v1/faces/groups/list');
    expect(req.request.body).toEqual({ min_size: 1 });
    req.flush(
      { detail: 'min_size must be >= 2' },
      { status: 400, statusText: 'Bad Request' },
    );

    expect(component.groupsError()?.status).toBe(400);

    fixture.detectChanges();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('min_size must be >= 2');
  });

  it('shows an empty groups snapshot with null run_id as "no rebuild has completed yet"', () => {
    const fixture = TestBed.createComponent(GroupsComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.listGroupsSnapshot();
    const req = httpMock.expectOne('/v1/faces/groups/list');
    // Null contract: key present, value null, when the user never set it.
    expect(req.request.body).toEqual({ min_size: null });
    const emptySnapshot: GroupsResponse = {
      threshold: 0.4,
      groups: [],
      run_id: null,
      built_at: null,
    };
    req.flush(emptySnapshot);

    fixture.detectChanges();
    expect(component.groupsSnapshot()?.run_id).toBeNull();
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text.toLowerCase()).toContain('no rebuild has completed yet');
  });

  it('lists runs newest first as returned, without re-sorting', () => {
    const fixture = TestBed.createComponent(GroupsComponent);
    fixture.detectChanges();
    const component = fixture.componentInstance;

    component.loadRuns();
    const req = httpMock.expectOne('/v1/faces/groups/rebuild');
    expect(req.request.method).toBe('GET');

    // The server's actual order is deliberately NOT ascending by
    // started_at — an implementation that sorts client-side (e.g. by
    // started_at ascending) would reorder these and fail the assertion
    // below, which checks run_id order exactly as flushed.
    const runs: GroupRebuildListResponse = {
      runs: [
        statusResponse('run-newest', 'completed', { started_at: '2026-10-16T05:10:00' }),
        statusResponse('run-middle', 'completed', { started_at: '2026-10-16T05:05:00' }),
        statusResponse('run-oldest', 'failed', { started_at: '2026-10-16T05:00:00' }),
      ],
    };
    req.flush(runs);

    expect(component.runs().map((r) => r.run_id)).toEqual([
      'run-newest',
      'run-middle',
      'run-oldest',
    ]);

    fixture.detectChanges();
    const rows = (fixture.nativeElement as HTMLElement).querySelectorAll(
      '[data-testid="run-row"]',
    );
    expect(rows.length).toBe(3);
    expect(rows[0].textContent).toContain('run-newest');
    expect(rows[1].textContent).toContain('run-middle');
    expect(rows[2].textContent).toContain('run-oldest');
  });

  it('cancels the poll on component destroy so no further status request is issued', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const component = fixture.componentInstance;

      component.rebuild();
      httpMock.expectOne('/v1/faces/groups/rebuild').flush(acceptedResponse('run-destroy'));
      expect(component.polling()).toBe(true);

      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      httpMock
        .expectOne('/v1/faces/groups/rebuild/run-destroy')
        .flush(statusResponse('run-destroy', 'running'));

      fixture.destroy();

      // Advance well past several intervals. httpMock.verify() in
      // afterEach will fail if any request is still outstanding, and the
      // explicit expectNone below proves no NEW status request fires
      // after destroy — not merely that a flag was flipped.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 5);
      httpMock.expectNone('/v1/faces/groups/rebuild/run-destroy');
    } finally {
      vi.useRealTimers();
    }
  });
});
