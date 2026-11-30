import { Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';

export interface VerifyResponse {
  face_id: string;
  match: boolean;
  score: number;
  threshold: number;
}

export interface SearchHit {
  face_id: string;
  score: number;
}

export interface SearchResponse {
  results: SearchHit[];
  threshold: number;
}

export interface LivenessResponse {
  ok: boolean;
  liveness_score: number | null;
}

export interface ChallengeLivenessResponse {
  ok: boolean;
  liveness_score: number | null;
}

export interface CountResponse {
  count: number;
}

@Component({
  selector: 'app-match-result',
  standalone: true,
  imports: [CommonModule],
  template: `
    @if (result) {
      <div class="result-block">
        <div class="text-xl font-bold">
          {{ result.match ? 'Match' : 'No match' }}
        </div>
        <div class="text-sm text-text-muted">
          Score: {{ (result.score * 100).toFixed(1) }}% / Threshold: {{ (result.threshold * 100).toFixed(1) }}%
        </div>
      </div>
    }
  `,
})
export class MatchResultComponent {
  @Input() result: VerifyResponse | null = null;
}

@Component({
  selector: 'app-search-hits',
  standalone: true,
  imports: [CommonModule],
  template: `
    @if (result) {
      <div class="result-block">
        @if ((result.results || []).length > 0) {
          <div class="text-sm font-semibold mb-2">Search Results</div>
          <ul class="space-y-1">
            @for (hit of result.results; track hit.face_id) {
              <li class="text-sm">
                <span class="text-text-muted">{{ hit.face_id }}</span>
                <span class="ml-2">{{ (hit.score * 100).toFixed(1) }}%</span>
              </li>
            }
          </ul>
        } @else {
          <div class="text-text-muted text-sm">No matches found</div>
        }
      </div>
    }
  `,
})
export class SearchHitsComponent {
  @Input() result: SearchResponse | null = null;
}

@Component({
  selector: 'app-liveness-verdict',
  standalone: true,
  imports: [CommonModule],
  template: `
    @if (result) {
      <div class="result-block">
        <div class="text-xl font-bold">
          {{ result.ok ? 'Live' : 'Not live' }}
        </div>
        @if (result.liveness_score !== null && result.liveness_score !== undefined) {
          <div class="text-sm text-text-muted">
            Score: {{ (result.liveness_score * 100).toFixed(1) }}%
          </div>
        }
      </div>
    }
  `,
})
export class LivenessVerdictComponent {
  @Input() result: LivenessResponse | ChallengeLivenessResponse | null = null;
}

@Component({
  selector: 'app-count-result',
  standalone: true,
  imports: [CommonModule],
  template: `
    @if (result) {
      <div class="result-block">
        <div class="text-3xl font-bold">{{ result.count }}</div>
        <div class="text-sm text-text-muted">faces enrolled</div>
      </div>
    }
  `,
})
export class CountResultComponent {
  @Input() result: CountResponse | null = null;
}
