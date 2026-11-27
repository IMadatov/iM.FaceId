import { HttpClient } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { Observable } from 'rxjs';

import {
  ChallengeLivenessRequest,
  ChallengeLivenessResponse,
  CheckResponse,
  ClearResponse,
  CountResponse,
  DeleteResponse,
  FaceExistsResponse,
  FaceIdResponse,
  FaceImageRequest,
  FaceListRequest,
  FaceListResponse,
  FaceLivenessRequest,
  FaceSearchRequest,
  FaceVerifyRequest,
  GroupRebuildAccepted,
  GroupRebuildListResponse,
  GroupRebuildRequest,
  GroupRebuildStatus,
  GroupsListRequest,
  GroupsResponse,
  HealthResponse,
  LivenessResponse,
  SearchResponse,
  StatsResponse,
  UpdateResponse,
  VerifyResponse,
} from './models';

/**
 * Thin typed wrapper over the iM.FaceId HTTP API. One method per endpoint,
 * each a single HttpClient call. Uses a relative base path ('') so requests
 * go to the serving origin — no CORS, no cross-origin config. No retries,
 * no interceptors, no error transformation: that is Task 4's job.
 */
@Injectable({ providedIn: 'root' })
export class FaceIdApiService {
  private readonly base = '';

  constructor(private readonly http: HttpClient) {}

  health(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>(`${this.base}/health`);
  }

  stats(): Observable<StatsResponse> {
    return this.http.get<StatsResponse>(`${this.base}/v1/stats`);
  }

  count(): Observable<CountResponse> {
    return this.http.get<CountResponse>(`${this.base}/v1/faces/count`);
  }

  enroll(req: FaceImageRequest): Observable<FaceIdResponse> {
    return this.http.post<FaceIdResponse>(`${this.base}/v1/faces`, req);
  }

  check(req: FaceImageRequest): Observable<CheckResponse> {
    return this.http.post<CheckResponse>(`${this.base}/v1/faces/check`, req);
  }

  update(faceId: string, req: FaceImageRequest): Observable<UpdateResponse> {
    return this.http.put<UpdateResponse>(`${this.base}/v1/faces/${faceId}`, req);
  }

  exists(faceId: string): Observable<FaceExistsResponse> {
    return this.http.get<FaceExistsResponse>(`${this.base}/v1/faces/${faceId}`);
  }

  delete(faceId: string): Observable<DeleteResponse> {
    return this.http.delete<DeleteResponse>(`${this.base}/v1/faces/${faceId}`);
  }

  clearAll(): Observable<ClearResponse> {
    return this.http.delete<ClearResponse>(`${this.base}/v1/faces`);
  }

  list(req: FaceListRequest): Observable<FaceListResponse> {
    return this.http.post<FaceListResponse>(`${this.base}/v1/faces/list`, req);
  }

  verify(faceId: string, req: FaceVerifyRequest): Observable<VerifyResponse> {
    return this.http.post<VerifyResponse>(
      `${this.base}/v1/faces/${faceId}/verify`,
      req,
    );
  }

  search(req: FaceSearchRequest): Observable<SearchResponse> {
    return this.http.post<SearchResponse>(`${this.base}/v1/faces/search`, req);
  }

  multiFrameLiveness(req: FaceLivenessRequest): Observable<LivenessResponse> {
    return this.http.post<LivenessResponse>(`${this.base}/v1/faces/liveness`, req);
  }

  challenge(req: ChallengeLivenessRequest): Observable<ChallengeLivenessResponse> {
    return this.http.post<ChallengeLivenessResponse>(
      `${this.base}/v1/faces/liveness/challenge`,
      req,
    );
  }

  rebuildGroups(req: GroupRebuildRequest): Observable<GroupRebuildAccepted> {
    return this.http.post<GroupRebuildAccepted>(
      `${this.base}/v1/faces/groups/rebuild`,
      req,
    );
  }

  listRebuildRuns(): Observable<GroupRebuildListResponse> {
    return this.http.get<GroupRebuildListResponse>(
      `${this.base}/v1/faces/groups/rebuild`,
    );
  }

  rebuildStatus(runId: string): Observable<GroupRebuildStatus> {
    return this.http.get<GroupRebuildStatus>(
      `${this.base}/v1/faces/groups/rebuild/${runId}`,
    );
  }

  listGroups(req: GroupsListRequest): Observable<GroupsResponse> {
    return this.http.post<GroupsResponse>(`${this.base}/v1/faces/groups/list`, req);
  }
}
