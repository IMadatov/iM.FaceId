import { Routes } from '@angular/router';

import { ChallengeComponent } from './panels/challenge/challenge.component';
import { DiagnosticsComponent } from './panels/diagnostics/diagnostics.component';
import { FacesComponent } from './panels/faces/faces.component';
import { GroupsComponent } from './panels/groups/groups.component';
import { LivenessComponent } from './panels/liveness/liveness.component';
import { MatchingComponent } from './panels/matching/matching.component';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'diagnostics' },
  { path: 'diagnostics', component: DiagnosticsComponent },
  { path: 'faces', component: FacesComponent },
  { path: 'matching', component: MatchingComponent },
  { path: 'liveness', component: LivenessComponent },
  { path: 'challenge', component: ChallengeComponent },
  { path: 'groups', component: GroupsComponent },
];
