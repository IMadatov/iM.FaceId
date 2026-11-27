/**
 * Typed mirrors of app/api/schemas.py and app/api/challenge_schemas.py.
 *
 * Field names and optionality are kept identical to the pydantic models.
 * A pydantic `X | None = None` becomes `X | null` here — optional override
 * fields are still required keys on the wire, explicitly carrying `null`
 * when unset, never omitted and never defaulted on the client.
 */

// ---------------------------------------------------------------------------
// Requests (app/api/schemas.py)
// ---------------------------------------------------------------------------

export interface FaceImageRequest {
  image_base64: string;
  liveness: boolean;
  blur_min_variance: number | null;
  brightness_min: number | null;
  brightness_max: number | null;
  min_side_px: number | null;
  liveness_threshold: number | null;
}

export interface FaceVerifyRequest extends FaceImageRequest {
  match_threshold: number | null;
}

export interface FaceSearchRequest extends FaceImageRequest {
  limit: number | null;
  min_score: number | null;
}

export interface FaceListRequest {
  limit: number | null;
  offset: number;
}

export interface GroupsListRequest {
  min_size: number | null;
}

export interface GroupRebuildRequest {
  min_score: number | null;
  min_size: number | null;
  top_k: number | null;
}

export interface FaceLivenessRequest {
  images_base64: string[];
  blur_min_variance: number | null;
  brightness_min: number | null;
  brightness_max: number | null;
  min_side_px: number | null;
  liveness_threshold: number | null;
  liveness_min_distance: number | null;
  liveness_min_planarity: number | null;
  liveness_min_view_change: number | null;
}

// ---------------------------------------------------------------------------
// Responses (app/api/schemas.py)
// ---------------------------------------------------------------------------

export interface HealthResponse {
  status: string;
  detail: string | null;
}

export interface FaceIdResponse {
  face_id: string;
  liveness_score: number | null;
}

export interface CheckResponse {
  ok: boolean;
  liveness_score: number | null;
}

export interface LivenessResponse {
  ok: boolean;
  liveness_score: number;
  frame_count: number;
  inter_frame_distance: number;
  planarity_residual: number | null;
}

export interface UpdateResponse {
  face_id: string;
  updated: boolean;
  liveness_score: number | null;
}

export interface DeleteResponse {
  face_id: string;
  deleted: boolean;
}

export interface ClearResponse {
  cleared: boolean;
  deleted_count: number;
}

export interface CountResponse {
  count: number;
}

export interface FaceExistsResponse {
  face_id: string;
  exists: boolean;
}

export interface FaceListResponse {
  face_ids: string[];
  total: number;
  limit: number;
  offset: number;
}

export interface StatsResponse {
  faces_count: number;
  store_ok: boolean;
  pipeline_ok: boolean;
}

export interface VerifyResponse {
  face_id: string;
  match: boolean;
  score: number;
  threshold: number;
  liveness_score: number | null;
}

export interface SearchHit {
  face_id: string;
  score: number;
}

export interface SearchResponse {
  results: SearchHit[];
  threshold: number;
  liveness_score: number | null;
}

export interface FaceGroup {
  face_ids: string[];
  size: number;
}

export interface GroupsResponse {
  threshold: number;
  groups: FaceGroup[];
  run_id: string | null;
  built_at: string | null;
}

export interface GroupRebuildAccepted {
  run_id: string;
  status: string;
}

export interface GroupRebuildStatus {
  run_id: string;
  status: string;
  threshold: number;
  top_k: number;
  min_size: number;
  face_count: number | null;
  group_count: number | null;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface GroupRebuildListResponse {
  runs: GroupRebuildStatus[];
}

// ---------------------------------------------------------------------------
// Challenge-response liveness (app/api/challenge_schemas.py)
// ---------------------------------------------------------------------------

export type ChallengeName = 'fit_oval' | 'approach';

export interface ChallengeStep {
  challenge: ChallengeName;
  image_base64: string;
}

export interface ChallengeLivenessRequest {
  steps: ChallengeStep[];

  // Shared image-quality gate (same names as the other endpoints).
  blur_min_variance: number | null;
  brightness_min: number | null;
  brightness_max: number | null;
  min_side_px: number | null;
  liveness_threshold: number | null;

  // Challenge-specific.
  center_tolerance: number | null;
  fill_ratio_far_min: number | null;
  fill_ratio_far_max: number | null;
  fill_ratio_near_min: number | null;
  fill_ratio_near_max: number | null;
  min_scale_growth: number | null;
  min_distance: number | null;
  same_subject_max_distance: number | null;
}

export interface StepMeasurements {
  min_side_px: number | null;
  blur_variance: number | null;
  brightness: number | null;
  center_offset: number | null;
  fill_ratio: number | null;
  liveness_score: number | null;
}

export interface StepResult {
  challenge: ChallengeName;
  ok: boolean;
  measurements: StepMeasurements;
}

export interface CrossStepMeasurements {
  scale_growth: number | null;
  inter_frame_distance: number | null;
}

export interface ChallengeLivenessResponse {
  ok: boolean;
  liveness_score: number;
  steps: StepResult[];
  cross_step: CrossStepMeasurements;
}

export interface ChallengeRejectedResponse {
  detail: string;
  failed_check: string;
  steps: StepResult[];
  cross_step: CrossStepMeasurements;
}
