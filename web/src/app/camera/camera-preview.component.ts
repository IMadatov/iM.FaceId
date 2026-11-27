import { Component, ElementRef, effect, inject, input, viewChild } from '@angular/core';

import { CameraService } from './camera.service';

/**
 * Renders the live camera preview: a `<video>` element bound to `stream`,
 * with an absolutely-positioned SVG ellipse overlay drawn centred at
 * `ovalHeightFraction` of the preview height when that fraction is
 * non-null. The oval is a visual guide only — it does not measure
 * anything, and this component never gates capture on it.
 *
 * In an insecure context (per `CameraService.isSecureContext()`), renders
 * a banner naming the HTTPS/localhost requirement instead of the video,
 * and never attempts to bind a stream — every panel that embeds this
 * component gets that guard for free rather than reimplementing it.
 *
 * This component owns the `<video>` element and the oval overlay only. It
 * does not reach into `MediaStream` internals or compute capture
 * dimensions — that is `CameraService`'s job.
 */
@Component({
  selector: 'app-camera-preview',
  standalone: true,
  template: `
    @if (insecureContext) {
      <div class="camera-preview camera-preview--insecure">
        <p class="camera-preview__banner">
          Camera access requires a secure context (HTTPS or localhost). This page was opened over
          plain HTTP from a non-localhost host, so the browser will not prompt for camera
          permission.
        </p>
      </div>
    } @else {
      <div class="camera-preview">
        <video #video class="camera-preview__video" autoplay muted playsinline></video>
        @if (ovalHeightFraction() !== null) {
          <svg class="camera-preview__overlay" preserveAspectRatio="none">
            <ellipse
              cx="50%"
              [attr.cy]="50 + '%'"
              [attr.rx]="ovalRxPercent()"
              [attr.ry]="ovalRyPercent()"
            />
          </svg>
        }
      </div>
    }
  `,
  styles: `
    .camera-preview {
      position: relative;
      display: inline-block;
    }
    .camera-preview__video {
      display: block;
      max-width: 100%;
    }
    .camera-preview__overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .camera-preview__overlay ellipse {
      fill: none;
      stroke: #00e676;
      stroke-width: 2;
    }
    .camera-preview--insecure {
      padding: 1rem;
      border: 1px solid #c00;
    }
    .camera-preview__banner {
      color: #c00;
      margin: 0;
    }
  `,
})
export class CameraPreviewComponent {
  private readonly cameraService = inject(CameraService);

  readonly stream = input<MediaStream | null>(null);
  readonly ovalHeightFraction = input<number | null>(null);

  readonly insecureContext = !this.cameraService.isSecureContext();

  private readonly videoRef = viewChild<ElementRef<HTMLVideoElement>>('video');

  constructor() {
    effect(() => {
      const video = this.videoRef()?.nativeElement;
      if (video) {
        video.srcObject = this.stream();
      }
    });
  }

  /** Oval width is a fixed fraction of its height, matching a face's aspect ratio. */
  protected ovalRyPercent(): string {
    const fraction = this.ovalHeightFraction();
    return `${((fraction ?? 0) * 100) / 2}%`;
  }

  protected ovalRxPercent(): string {
    const fraction = this.ovalHeightFraction();
    // A typical face is narrower than tall; fix the oval's aspect ratio at
    // 3:4 (width:height) so it reads as a face outline rather than a circle.
    return `${((fraction ?? 0) * 0.75 * 100) / 2}%`;
  }
}
