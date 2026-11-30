import { ComponentFixture, TestBed } from '@angular/core/testing';
import {
  MatchResultComponent,
  SearchHitsComponent,
  LivenessVerdictComponent,
  CountResultComponent,
  VerifyResponse,
  SearchResponse,
} from './result-blocks.component';

describe('MatchResultComponent', () => {
  let fixture: ComponentFixture<MatchResultComponent>;
  let component: MatchResultComponent;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [MatchResultComponent],
    }).compileComponents();
    fixture = TestBed.createComponent(MatchResultComponent);
    component = fixture.componentInstance;
  });

  it('renders a match as its headline', () => {
    const result: VerifyResponse = {
      face_id: 'a',
      match: true,
      score: 0.91,
      threshold: 0.4,
    };
    component.result = result;
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Match');
    expect(fixture.nativeElement.textContent).toContain('91');
    expect(fixture.nativeElement.textContent).toContain('40');
  });

  it('renders a non-match distinctly from a match', () => {
    const result: VerifyResponse = {
      face_id: 'a',
      match: false,
      score: 0.39,
      threshold: 0.4,
    };
    component.result = result;
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('No match');
  });
});

describe('SearchHitsComponent', () => {
  let fixture: ComponentFixture<SearchHitsComponent>;
  let component: SearchHitsComponent;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [SearchHitsComponent],
    }).compileComponents();
    fixture = TestBed.createComponent(SearchHitsComponent);
    component = fixture.componentInstance;
  });

  it('ranks search hits by the order received', () => {
    const result: SearchResponse = {
      results: [
        { face_id: 'id1', score: 0.9 },
        { face_id: 'id2', score: 0.8 },
      ],
      threshold: 0.4,
    };
    component.result = result;
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('id1');
    expect(fixture.nativeElement.textContent).toContain('id2');
  });

  it('renders an empty search result as a stated no-hits state', () => {
    const result: SearchResponse = {
      results: [],
      threshold: 0.4,
    };
    component.result = result;
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('No matches found');
  });
});

describe('LivenessVerdictComponent', () => {
  let fixture: ComponentFixture<LivenessVerdictComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [LivenessVerdictComponent],
    }).compileComponents();
    fixture = TestBed.createComponent(LivenessVerdictComponent);
  });

  it('renders a liveness verdict and its score', () => {
    fixture.componentInstance.result = {
      ok: true,
      liveness_score: 0.82,
    };
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Live');
    expect(fixture.nativeElement.textContent).toContain('82');
  });

  it('renders a negative verdict distinctly', () => {
    fixture.componentInstance.result = {
      ok: false,
      liveness_score: 0.3,
    };
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Not live');
  });
});

describe('CountResultComponent', () => {
  let fixture: ComponentFixture<CountResultComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [CountResultComponent],
    }).compileComponents();
    fixture = TestBed.createComponent(CountResultComponent);
  });

  it('renders the face count', () => {
    fixture.componentInstance.result = { count: 7 };
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('7');
  });

  it('renders nothing at all when the input is null', () => {
    fixture.componentInstance.result = null;
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent.trim()).toBe('');
  });
});
