import { Component, OnDestroy, signal } from '@angular/core';
import { HttpErrorResponse } from '@angular/common/http';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';

import { FaceIdApiService } from '../../api/face-id-api.service';
import { normaliseError, NormalisedError } from '../../api/api-error';
import { JsonResultComponent } from '../../shared/json-result.component';
import type {
  GroupRebuildRequest,
  GroupRebuildStatus,
  GroupsListRequest,
  GroupsResponse,
} from '../../api/models';

/** Matches the client pseudocode in docs/CLIENT_API.md ("sleep(500ms)"). */
const POLL_INTERVAL_MS = 500;

/**
 * The only two terminal values of `GroupRebuildStatus.status`. The field is
 * typed `string` on the server (app/api/schemas.py), not a closed union, so
 * this panel must not switch on an assumed-exhaustive set: any status other
 * than these two keeps the poll alive, including one the UI has never seen
 * before.
 */
const TERMINAL_STATUSES = new Set(['completed', 'failed']);

/**
 * Group-clustering panel: trigger an async rebuild, poll its status on a
 * 500 ms interval until it reaches a terminal state, list past runs, and
 * read the current snapshot.
 *
 * This is the only panel in the plan with a timer — every other panel was
 * explicitly forbidden one. The poll is scoped tightly and torn down in
 * two halves, both released together in `stopPolling()` (called when a run
 * reaches `completed`/`failed`, when a status request itself errors, and
 * from `ngOnDestroy`):
 *
 *   - `pollHandle`, the `setInterval` handle, cleared via `clearInterval`
 *     so no further tick is ever scheduled;
 *   - `pollRequest`, the subscription for the status request a tick has
 *     already put on the wire, unsubscribed so that request is actually
 *     aborted.
 *
 * Both are needed: `clearInterval` alone stops future ticks but cannot
 * abort a request already issued, which would leave one request in flight
 * past teardown and let its callback write a signal on a destroyed
 * component. With both, navigating away really does leave nothing in
 * flight.
 *
 * One handle is enough because a tick that finds `pollRequest` non-null
 * skips itself rather than issuing a second request: there is never more
 * than one status request in flight, so the single handle is always the
 * right one and a response can never land out of order.
 *
 * All async-written state is a signal — the zoneless app would otherwise
 * show a frozen panel while the poll keeps firing requests underneath it.
 */
@Component({
  selector: 'app-groups',
  standalone: true,
  imports: [FormsModule, JsonResultComponent],
  template: `
    <section>
      <h2>Groups</h2>

      <div class="groups__row">
        <h3>Rebuild</h3>
        <label>
          min_score
          <input type="number" name="rebuildMinScore" [(ngModel)]="rebuildMinScore" />
        </label>
        <label>
          min_size
          <input type="number" name="rebuildMinSize" [(ngModel)]="rebuildMinSize" />
        </label>
        <label>
          top_k
          <input type="number" name="rebuildTopK" [(ngModel)]="rebuildTopK" />
        </label>
        <!-- The disabled binding includes polling() so that it matches the
             label on the line below, which already reads "Rebuilding…"
             for the whole of the poll.
             Without it the button re-enables the moment the 202 lands and
             a user who clicks the control that just told them it is busy
             discards the live poll and fires a second POST, which the
             server answers 409 — and the first run's progress display is
             gone with no way to re-attach, because the run_id was
             cleared. -->
        <button type="button" [disabled]="rebuildSubmitting() || polling()" (click)="rebuild()">
          {{ rebuildSubmitting() || polling() ? 'Rebuilding…' : 'Start rebuild' }}
        </button>

        @if (currentStatus()) {
          <div class="groups__status">
            <p>run_id: {{ currentStatus()!.run_id }}, status: {{ currentStatus()!.status }}</p>
            <p>
              face_count: {{ fmt(currentStatus()!.face_count) }}, group_count:
              {{ fmt(currentStatus()!.group_count) }}
            </p>
            <p>
              started_at: {{ fmt(currentStatus()!.started_at) }}, finished_at:
              {{ fmt(currentStatus()!.finished_at) }}
            </p>
            @if (currentStatus()!.status === 'failed') {
              <p class="groups__error">error: {{ fmt(currentStatus()!.error) }}</p>
            }
          </div>
        } @else if (acceptedRunId()) {
          <!-- Between the 202 and the first status poll landing: the
               accept body only carries run_id/status, not the full
               GroupRebuildStatus shape, so this is rendered from its own
               signal rather than a GroupRebuildStatus faked up with
               misleading zeros for threshold/top_k/min_size. -->
          <p>run_id: {{ acceptedRunId() }}, status: {{ acceptedStatus() }}</p>
        }

        <app-json-result [result]="null" [error]="rebuildError()" />
      </div>

      <div class="groups__row">
        <h3>Past runs</h3>
        <button type="button" (click)="loadRuns()">List runs</button>
        @if (runs().length > 0) {
          <table class="groups__runs-table">
            <thead>
              <tr>
                <th>run_id</th>
                <th>status</th>
                <th>face_count</th>
                <th>group_count</th>
                <th>error</th>
                <th>started_at</th>
                <th>finished_at</th>
              </tr>
            </thead>
            <tbody>
              <!-- Rendered in the order the server returned, unsorted. -->
              @for (run of runs(); track run.run_id) {
                <tr data-testid="run-row">
                  <td>{{ run.run_id }}</td>
                  <td>{{ run.status }}</td>
                  <td>{{ fmt(run.face_count) }}</td>
                  <td>{{ fmt(run.group_count) }}</td>
                  <td>{{ fmt(run.error) }}</td>
                  <td>{{ fmt(run.started_at) }}</td>
                  <td>{{ fmt(run.finished_at) }}</td>
                </tr>
              }
            </tbody>
          </table>
        }
        <app-json-result [result]="null" [error]="runsError()" />
      </div>

      <div class="groups__row">
        <h3>Groups snapshot</h3>
        <label>
          min_size
          <input type="number" name="listMinSize" [(ngModel)]="listMinSize" />
        </label>
        <button type="button" (click)="listGroupsSnapshot()">Load snapshot</button>

        @if (groupsSnapshot()) {
          @if (groupsSnapshot()!.run_id === null) {
            <!-- Distinct from a completed rebuild that found zero groups:
                 run_id null means no rebuild has ever completed. -->
            <p>No rebuild has completed yet.</p>
          } @else {
            <p>
              run_id: {{ groupsSnapshot()!.run_id }}, built_at:
              {{ fmt(groupsSnapshot()!.built_at) }}, threshold:
              {{ groupsSnapshot()!.threshold }}
            </p>
            @if (groupsSnapshot()!.groups.length === 0) {
              <p>No groups found.</p>
            } @else {
              <ul>
                @for (group of groupsSnapshot()!.groups; track $index) {
                  <li>size {{ group.size }}: {{ group.face_ids.join(', ') }}</li>
                }
              </ul>
            }
          }
        }
        <app-json-result [result]="null" [error]="groupsError()" />
      </div>
    </section>
  `,
  styles: `
    .groups__error {
      color: #c00;
    }
    .groups__runs-table {
      border-collapse: collapse;
    }
    .groups__runs-table th,
    .groups__runs-table td {
      border: 1px solid #ccc;
      padding: 0.25rem 0.5rem;
    }
  `,
})
export class GroupsComponent implements OnDestroy {
  rebuildMinScore: number | null = null;
  rebuildMinSize: number | null = null;
  rebuildTopK: number | null = null;

  listMinSize: number | null = null;

  readonly rebuildSubmitting = signal(false);
  readonly polling = signal(false);
  readonly currentStatus = signal<GroupRebuildStatus | null>(null);
  readonly rebuildError = signal<NormalisedError | null>(null);

  /** Bootstrapped from the 202 accept body, which carries only run_id and
   * status — not the full GroupRebuildStatus shape. Cleared once the first
   * real status poll lands in `currentStatus`. */
  readonly acceptedRunId = signal<string | null>(null);
  readonly acceptedStatus = signal<string | null>(null);

  readonly runs = signal<GroupRebuildStatus[]>([]);
  readonly runsError = signal<NormalisedError | null>(null);

  readonly groupsSnapshot = signal<GroupsResponse | null>(null);
  readonly groupsError = signal<NormalisedError | null>(null);

  /** Interval handle for the poll. Held so ngOnDestroy can actually cancel
   * it rather than merely flip a flag the poll callback checks later. */
  private pollHandle: ReturnType<typeof setInterval> | null = null;

  /** Subscription for the status request a tick currently has in flight.
   * Held alongside `pollHandle` because `clearInterval` stops future ticks
   * but cannot abort a request already issued; unsubscribing an
   * HttpClient subscription does abort it. */
  private pollRequest: Subscription | null = null;

  constructor(private readonly api: FaceIdApiService) {}

  ngOnDestroy(): void {
    this.stopPolling();
  }

  private stopPolling(): void {
    if (this.pollHandle !== null) {
      clearInterval(this.pollHandle);
      this.pollHandle = null;
    }
    // Abort whatever a tick already put on the wire, so teardown leaves
    // no request in flight and no late signal write against a destroyed
    // component.
    if (this.pollRequest !== null) {
      this.pollRequest.unsubscribe();
      this.pollRequest = null;
    }
    this.polling.set(false);
  }

  fmt(value: number | string | null | undefined): string {
    return value === null || value === undefined ? '—' : String(value);
  }

  rebuild(): void {
    // In-flight guard: gates the button additively and short-circuits the
    // handler itself, cleared on both the success and error paths so a
    // failed rebuild request does not permanently disable the control.
    if (this.rebuildSubmitting()) {
      return;
    }

    this.rebuildSubmitting.set(true);
    this.rebuildError.set(null);
    this.currentStatus.set(null);
    this.acceptedRunId.set(null);
    this.acceptedStatus.set(null);
    this.stopPolling();

    const req: GroupRebuildRequest = {
      min_score: this.rebuildMinScore,
      min_size: this.rebuildMinSize,
      top_k: this.rebuildTopK,
    };

    this.api.rebuildGroups(req).subscribe({
      next: (res) => {
        this.rebuildSubmitting.set(false);
        // A 202 is "accepted", not "finished" — render the status it
        // carries (which the server sets to "running") rather than
        // presenting the rebuild as already done.
        this.acceptedRunId.set(res.run_id);
        this.acceptedStatus.set(res.status);
        this.startPolling(res.run_id);
      },
      error: (err: HttpErrorResponse) => {
        this.rebuildSubmitting.set(false);
        this.rebuildError.set(normaliseError(err));
      },
    });
  }

  private startPolling(runId: string): void {
    this.polling.set(true);
    this.pollHandle = setInterval(() => {
      // Skip the tick entirely while a status request is still
      // outstanding, rather than issuing a second one and overwriting the
      // first's abort handle. The overwrite made the earlier request
      // unabortable and able to land *after* the poll had already stopped:
      // a slow status call (a rebuild over a large store takes ~1.2 s
      // against a 500 ms interval) would see tick 2's `completed` fire
      // stopPolling(), which unsubscribed only tick 2, and then tick 1's
      // earlier `running` body would overwrite currentStatus — leaving a
      // finished run displayed as permanently mid-flight with the interval
      // already cleared, so nothing would ever correct it.
      //
      // Skipping, rather than holding a set of in-flight subscriptions,
      // keeps the deliberate two-handle teardown intact (one interval, one
      // request) and makes out-of-order landing impossible rather than
      // merely abortable. A slow server then polls at its own response
      // rate, which is the better behaviour anyway.
      if (this.pollRequest !== null) {
        return;
      }

      const sub = this.api.rebuildStatus(runId).subscribe({
        next: (status) => {
          this.pollRequest = null;
          this.currentStatus.set(status);
          // Stop only on a recognised terminal status. Any other value —
          // including one this UI has never seen — keeps the poll alive;
          // treating an unfamiliar status as terminal would abandon a
          // run that is still actually running.
          if (TERMINAL_STATUSES.has(status.status)) {
            this.stopPolling();
          }
        },
        error: (err: HttpErrorResponse) => {
          // A failed poll request itself (not a failed run) stops the
          // poll and surfaces the error — no retry, no backoff. Cleared
          // first so stopPolling() does not unsubscribe the very
          // subscription whose error callback is running.
          this.pollRequest = null;
          this.stopPolling();
          this.rebuildError.set(normaliseError(err));
        },
      });

      // Only retain the handle if the request is genuinely still open. If
      // the response landed synchronously the callback above has already
      // nulled `pollRequest`, and assigning here would resurrect a closed
      // subscription into the field the skip-check reads — permanently
      // skipping every subsequent tick.
      if (!sub.closed) {
        this.pollRequest = sub;
      }
    }, POLL_INTERVAL_MS);
  }

  loadRuns(): void {
    this.runsError.set(null);
    this.api.listRebuildRuns().subscribe({
      next: (res) => this.runs.set(res.runs),
      error: (err: HttpErrorResponse) => this.runsError.set(normaliseError(err)),
    });
  }

  listGroupsSnapshot(): void {
    this.groupsError.set(null);
    // No client-side floor on min_size: the server is the sole authority,
    // and a value below 2 is sent through unchanged so the server's own
    // 400 is what the user sees.
    const req: GroupsListRequest = { min_size: this.listMinSize };
    this.api.listGroups(req).subscribe({
      next: (res) => this.groupsSnapshot.set(res),
      error: (err: HttpErrorResponse) => this.groupsError.set(normaliseError(err)),
    });
  }
}
