import { Routes } from '@angular/router';

import { DiagnosticsComponent } from './panels/diagnostics/diagnostics.component';
import { FacesComponent } from './panels/faces/faces.component';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'diagnostics' },
  { path: 'diagnostics', component: DiagnosticsComponent },
  { path: 'faces', component: FacesComponent },
];
