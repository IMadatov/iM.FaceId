import { TestBed } from '@angular/core/testing';
import { Location } from '@angular/common';
import { Router } from '@angular/router';

import { appConfig } from './app.config';

describe('appConfig', () => {
  it('configures the router with hash location so deep links survive the StaticFiles mount', () => {
    TestBed.configureTestingModule({
      providers: [...appConfig.providers],
    });

    const router = TestBed.inject(Router);
    const location = TestBed.inject(Location);

    router.navigate(['/faces']);

    // HashLocationStrategy prefixes the path with '#' — a plain
    // PathLocationStrategy would instead produce '/faces'.
    expect(location.prepareExternalUrl('/faces')).toBe('#/faces');
  });
});
