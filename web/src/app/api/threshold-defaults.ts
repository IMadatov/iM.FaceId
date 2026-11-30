/**
 * Shipped threshold defaults from app/config.py.
 * Tests pin this file to Settings() — do not edit without updating tests/test_threshold_defaults_drift.py
 */

export const SHIPPED_DEFAULTS: Record<string, number> = {
  blur_min_variance: 50.0,
  brightness_min: 40.0,
  brightness_max: 220.0,
  min_side_px: 80.0,
  match_threshold: 0.4,
  liveness_threshold: 0.5,
  liveness_min_distance: 0.05,
  liveness_min_planarity: 0.06,
  liveness_min_view_change: 0.025,
  center_tolerance: 0.08,
  fill_ratio_far_min: 0.3,
  fill_ratio_far_max: 0.45,
  fill_ratio_near_min: 0.6,
  fill_ratio_near_max: 0.85,
  min_scale_growth: 1.3,
  same_subject_max_distance: 0.6,
  min_distance: 0.05,
};

export const SERVER_LIMITS = {
  maxFrames: 5,
  maxImageSide: 640,
};
