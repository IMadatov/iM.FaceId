import { TestBed } from '@angular/core/testing';

import { CameraPreviewComponent } from './camera-preview.component';
import { CameraService } from './camera.service';

describe('CameraPreviewComponent (smoke)', () => {
  it('renders the insecure banner when isSecureContext() is false', () => {
    TestBed.configureTestingModule({
      imports: [CameraPreviewComponent],
      providers: [
        {
          provide: CameraService,
          useValue: { isSecureContext: () => false },
        },
      ],
    });

    const fixture = TestBed.createComponent(CameraPreviewComponent);
    fixture.detectChanges();

    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('secure context');
    expect(fixture.nativeElement.querySelector('video')).toBeNull();
  });

  it('renders the video and oval overlay when secure and a fraction is set', () => {
    TestBed.configureTestingModule({
      imports: [CameraPreviewComponent],
      providers: [
        {
          provide: CameraService,
          useValue: { isSecureContext: () => true },
        },
      ],
    });

    const fixture = TestBed.createComponent(CameraPreviewComponent);
    fixture.componentRef.setInput('ovalHeightFraction', 0.37);
    fixture.detectChanges();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('video')).not.toBeNull();
    expect(el.querySelector('ellipse')).not.toBeNull();
  });

  it('renders no oval overlay when the fraction is null', () => {
    TestBed.configureTestingModule({
      imports: [CameraPreviewComponent],
      providers: [
        {
          provide: CameraService,
          useValue: { isSecureContext: () => true },
        },
      ],
    });

    const fixture = TestBed.createComponent(CameraPreviewComponent);
    fixture.detectChanges();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.querySelector('video')).not.toBeNull();
    expect(el.querySelector('ellipse')).toBeNull();
  });
});
