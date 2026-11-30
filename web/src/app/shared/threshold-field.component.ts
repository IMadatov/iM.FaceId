import {
  Component,
  Input,
  Output,
  EventEmitter,
  signal,
  computed,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { SHIPPED_DEFAULTS } from '../api/threshold-defaults';

export function isOutOfBand(
  field: string,
  value: number | null
): boolean {
  if (value === null) return false;
  const shipped = SHIPPED_DEFAULTS[field];
  if (!shipped || shipped === 0) return false;
  return value < shipped / 10 || value > shipped * 10;
}

@Component({
  selector: 'app-threshold-field',
  standalone: true,
  imports: [CommonModule],
  template: `
    <label class="field">
      <span class="field-label">{{ field }}</span>
      <input
        type="number"
        class="field-input"
        [name]="field"
        [placeholder]="placeholderText()"
        [value]="value !== null ? value : ''"
        (input)="onInput($event)"
        data-test="input"
      />
      @if (showWarning()) {
        <div class="threshold-field__warning">
          <span class="text-danger-text">Out of range</span>
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            (click)="reset()"
            data-test="reset"
          >
            Reset
          </button>
        </div>
      }
    </label>
  `,
  styles: [
    `
      .field {
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
      }
      .field-label {
        font-size: 0.875rem;
        color: var(--color-text-muted);
      }
      .threshold-field__warning {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        font-size: 0.875rem;
        color: var(--color-danger-text);
      }
      .btn-sm {
        padding: 0.25rem 0.5rem;
        font-size: 0.75rem;
      }
    `,
  ],
})
export class ThresholdFieldComponent {
  @Input() field!: string;
  @Input() value: number | null = null;
  @Output() valueChange = new EventEmitter<number | null>();

  placeholderText = computed(() => {
    const shipped = SHIPPED_DEFAULTS[this.field];
    return shipped !== undefined ? `shipped default: ${shipped}` : '';
  });

  showWarning = computed(() => isOutOfBand(this.field, this.value));

  onInput(event: Event): void {
    const input = event.target as HTMLInputElement;
    const val = input.value.trim();
    const numVal = val === '' ? null : parseFloat(val);
    this.value = numVal;
    this.valueChange.emit(numVal);
  }

  reset(): void {
    this.value = null;
    this.valueChange.emit(null);
  }
}
