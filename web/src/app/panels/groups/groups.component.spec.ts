import { TestBed } from '@angular/core/testing';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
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
      httpMock.expectOne('/v1/faces/groups/rebuild/run-err').flush(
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

  it('stops polling when a status request itself fails and surfaces the error', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const component = fixture.componentInstance;

      component.rebuild();
      httpMock.expectOne('/v1/faces/groups/rebuild').flush(acceptedResponse('run-poll-500'));

      // First tick resolves normally, so the run is genuinely mid-flight
      // and NOT in a terminal state when the transport failure lands —
      // this is a failed poll *request*, not a failed run.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      httpMock
        .expectOne('/v1/faces/groups/rebuild/run-poll-500')
        .flush(statusResponse('run-poll-500', 'running'));
      expect(component.polling()).toBe(true);

      // Second tick errors.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      httpMock
        .expectOne('/v1/faces/groups/rebuild/run-poll-500')
        .flush(
          { detail: 'group run store unavailable' },
          { status: 500, statusText: 'Internal Server Error' },
        );

      expect(component.polling()).toBe(false);
      expect(component.rebuildError()?.status).toBe(500);

      fixture.detectChanges();
      const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
      expect(text).toContain('group run store unavailable');

      // The discriminating half: an implementation that surfaced the
      // error but left the interval running would issue more status
      // requests here and fail this, plus httpMock.verify() in afterEach.
      // No retry and no backoff either — a retrying implementation would
      // also trip this.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 5);
      httpMock.expectNone('/v1/faces/groups/rebuild/run-poll-500');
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
    req.flush({ detail: 'a rebuild is already running' }, { status: 409, statusText: 'Conflict' });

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
    req.flush({ detail: 'min_size must be >= 2' }, { status: 400, statusText: 'Bad Request' });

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
    const rows = (fixture.nativeElement as HTMLElement).querySelectorAll('[data-testid="run-row"]');
    expect(rows.length).toBe(3);
    expect(rows[0].textContent).toContain('run-newest');
    expect(rows[1].textContent).toContain('run-middle');
    expect(rows[2].textContent).toContain('run-oldest');
  });

  it('cancels the in-flight status request and schedules no more on destroy', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const component = fixture.componentInstance;

      component.rebuild();
      httpMock.expectOne('/v1/faces/groups/rebuild').flush(acceptedResponse('run-destroy'));
      expect(component.polling()).toBe(true);

      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      const poll1 = httpMock.expectOne('/v1/faces/groups/rebuild/run-destroy');
      poll1.flush(statusResponse('run-destroy', 'running'));

      // Let a second tick fire and deliberately leave it IN FLIGHT —
      // not flushed. This is the request that must be aborted by
      // teardown, and the half a clearInterval-only implementation
      // cannot deliver: clearInterval stops future ticks but cannot
      // abort a request already issued.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      const inFlight = httpMock.expectOne('/v1/faces/groups/rebuild/run-destroy');
      expect(inFlight.cancelled).toBe(false);

      fixture.destroy();

      // The already-issued request is actually aborted, not merely
      // orphaned to resolve later into a torn-down component's signals.
      expect(inFlight.cancelled).toBe(true);

      // And no NEW status request is scheduled afterwards — the other
      // half of cancellation, which clearInterval does provide.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 5);
      httpMock.expectNone('/v1/faces/groups/rebuild/run-destroy');
    } finally {
      vi.useRealTimers();
    }
  });

  // Finding 7 (whole-branch review). A status request that outlives the
  // 500 ms interval used to have its abort handle overwritten by the next
  // tick, making it unabortable and able to land out of order. The
  // sequence below is exactly the reported failure: tick 1's request stays
  // outstanding across tick 2's deadline, and tick 2 must not issue a
  // second one. With the skip removed, expectOne() sees two matching open
  // requests and throws.
  it('skips a poll tick while a status request is still outstanding', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const component = fixture.componentInstance;
      const statusUrl = '/v1/faces/groups/rebuild/run-slow';

      component.rebuild();
      httpMock.expectOne('/v1/faces/groups/rebuild').flush(acceptedResponse('run-slow'));

      // Tick 1 issues request A and it stays outstanding — a rebuild over
      // a large store takes well over one interval. match() rather than
      // expectOne() throughout, because expectOne() also removes what it
      // matched from the controller's open list, which would make the
      // "no second request" observation below vacuous.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      const firstWindow = httpMock.match(statusUrl);
      expect(firstWindow.length).toBe(1);
      const a = firstWindow[0];

      // Tick 2 and tick 3 both fall due while A is still in flight — it has
      // deliberately not been flushed. Neither tick may issue a request.
      // Without the skip check this is 2: one request per tick, each
      // overwriting the previous tick's abort handle.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 2);
      expect(httpMock.match(statusUrl).length).toBe(0);

      // A lands: still running, so the poll continues at the server's own
      // response rate.
      a.flush(statusResponse('run-slow', 'running'));
      expect(component.polling()).toBe(true);

      // The next tick is now free to issue request B.
      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      const b = httpMock.expectOne('/v1/faces/groups/rebuild/run-slow');
      b.flush(
        statusResponse('run-slow', 'completed', {
          face_count: 11,
          group_count: 3,
          finished_at: '2026-10-16T05:00:05',
        }),
      );

      // The terminal status stands: there is no earlier in-flight request
      // left to overwrite it with a stale "running" body, which was the
      // reported harm — a finished run displayed as permanently mid-flight
      // with the interval already cleared.
      expect(component.polling()).toBe(false);
      expect(component.currentStatus()?.status).toBe('completed');
      expect(component.currentStatus()?.face_count).toBe(11);

      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 3);
      httpMock.expectNone('/v1/faces/groups/rebuild/run-slow');
    } finally {
      vi.useRealTimers();
    }
  });

  // Finding 9 (whole-branch review): the button's disabled binding read
  // only rebuildSubmitting(), while its label branched on
  // rebuildSubmitting() || polling(). Between the 202 and the terminal
  // status it was therefore clickable while reading "Rebuilding…", and
  // clicking it discarded the live poll and fired a second POST the server
  // answers 409 — with the first run's progress gone and its run_id
  // cleared, so there was no way to re-attach.
  it('keeps the rebuild button disabled for as long as it reads Rebuilding', async () => {
    vi.useFakeTimers();
    try {
      const fixture = TestBed.createComponent(GroupsComponent);
      fixture.detectChanges();
      const el = fixture.nativeElement as HTMLElement;

      const button = () =>
        Array.from(el.querySelectorAll('button')).find((b) =>
          /Rebuilding|Start rebuild/.test(b.textContent ?? ''),
        ) as HTMLButtonElement;

      expect(button().textContent?.trim()).toBe('Start rebuild');
      expect(button().disabled).toBe(false);

      button().click();
      httpMock.expectOne('/v1/faces/groups/rebuild').flush(acceptedResponse('run-label'));
      await vi.advanceTimersByTimeAsync(0);
      fixture.detectChanges();

      // The 202 has cleared rebuildSubmitting, but polling() is now true:
      // the label says busy, so the control must be unclickable.
      expect(button().textContent?.trim()).toBe('Rebuilding…');
      expect(button().disabled).toBe(true);

      await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
      httpMock
        .expectOne('/v1/faces/groups/rebuild/run-label')
        .flush(statusResponse('run-label', 'completed'));
      await vi.advanceTimersByTimeAsync(0);
      fixture.detectChanges();

      // And re-enabled, with the label back, once the run is terminal.
      expect(button().textContent?.trim()).toBe('Start rebuild');
      expect(button().disabled).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });
});
