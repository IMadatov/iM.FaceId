import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ThresholdFieldComponent, isOutOfBand } from './threshold-field.component';

describe('isOutOfBand', () => {
  it('is false for an untouched field', () => {
    expect(isOutOfBand('liveness_min_view_change', null)).toBe(false);
  });
  it('is true for the value that caused the original 422', () => {
    expect(isOutOfBand('liveness_min_view_change', 2)).toBe(true);     // 80x of 0.025
  });
  it('is true for 83x the planarity default', () => {
    expect(isOutOfBand('liveness_min_planarity', 5)).toBe(true);       // 83x of 0.06
  });
  it('is false at exactly ten times the default', () => {
    expect(isOutOfBand('liveness_min_view_change', 0.25)).toBe(false);
  });
  it('is false at exactly one tenth of the default', () => {
    expect(isOutOfBand('liveness_min_view_change', 0.0025)).toBe(false);
  });
  it('is false for ordinary tuning', () => {
    expect(isOutOfBand('liveness_threshold', 0.4)).toBe(false);
  });
});

describe('ThresholdFieldComponent', () => {
  let component: ThresholdFieldComponent;
  let fixture: ComponentFixture<ThresholdFieldComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ThresholdFieldComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(ThresholdFieldComponent);
    component = fixture.componentInstance;
  });

  it('shows the shipped default as the input placeholder', () => {
    component.field = 'liveness_min_view_change';
    fixture.detectChanges();
    const input = fixture.nativeElement.querySelector('input');
    expect(input.placeholder).toContain('0.025');
  });

  it('leaves the input value empty when untouched', () => {
    component.field = 'liveness_min_view_change';
    fixture.detectChanges();
    const input = fixture.nativeElement.querySelector('input');
    expect(input.value).toBe('');
  });

  it('emits null, not the default, when the field is cleared', () => {
    component.field = 'liveness_min_view_change';
    component.value = 0.5;
    fixture.detectChanges();

    let emitted: number | null = null;
    component.valueChange.subscribe((val: number | null) => {
      emitted = val;
    });

    const input = fixture.nativeElement.querySelector('input');
    input.value = '';
    input.dispatchEvent(new Event('input'));
    fixture.detectChanges();

    expect(emitted).toBe(null);
  });

  it('marks the field and offers a reset when out of band', () => {
    component.field = 'liveness_min_view_change';
    component.value = 2;
    fixture.detectChanges();

    const warning = fixture.nativeElement.querySelector('.threshold-field__warning');
    expect(warning).toBeTruthy();
    const resetBtn = fixture.nativeElement.querySelector('[data-test="reset"]');
    expect(resetBtn).toBeTruthy();
    expect(resetBtn.textContent).toContain('Reset');
  });

  it('renders no warning for an in-band value', () => {
    component.field = 'liveness_min_view_change';
    component.value = 0.25;
    fixture.detectChanges();

    const warning = fixture.nativeElement.querySelector('.threshold-field__warning');
    expect(warning).toBeFalsy();
  });

  it('reset returns the field to null', () => {
    component.field = 'liveness_min_view_change';
    component.value = 2;
    fixture.detectChanges();

    let emitted: number | null = null;
    component.valueChange.subscribe((val: number | null) => {
      emitted = val;
    });

    const resetBtn = fixture.nativeElement.querySelector('[data-test="reset"]');
    resetBtn.click();
    fixture.detectChanges();

    expect(emitted).toBe(null);
    const input = fixture.nativeElement.querySelector('input');
    expect(input.value).toBe('');
  });

  it('never renders a disabled attribute on anything', () => {
    component.field = 'liveness_min_view_change';
    component.value = 2;
    fixture.detectChanges();

    const inputs = fixture.nativeElement.querySelectorAll('input, button');
    inputs.forEach((el: any) => {
      expect(el.disabled).toBe(false);
    });
  });
});
