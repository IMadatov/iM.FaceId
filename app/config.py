from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "faces"
    # Override via .env (see .env.example). Do not commit real passwords.
    database_url: str = "postgresql+psycopg://imfaceid@localhost:5432/imfaceid"
    face_match_threshold: float = 0.40
    face_search_min_score: float = 0.40
    face_search_default_limit: int = 5
    face_search_max_limit: int = 20
    face_groups_min_size: int = 2
    face_groups_max_faces: int = 5000  # legacy; unused by ANN groups path
    face_groups_ann_top_k: int = 20
    face_groups_keep_runs: int = 2
    face_list_default_limit: int = 100
    face_list_max_limit: int = 1000
    model_dir: str = "./models"
    liveness_model_path: str = "./models/liveness/minifasnet_v2.onnx"
    gender_model_path: str = "./models/gender/genderage.onnx"
    liveness_threshold: float = 0.50
    liveness_crop_scale: float = 2.7
    liveness_max_frames: int = 5
    liveness_min_distance: float = 0.05  # NEEDS TUNING: min max-pairwise cosine distance
    # Motion-parallax check. Synthetic 25mm-nose faces score 0.12 at 15 deg of
    # yaw and 0.16 at 20; a flat photo scores 0.00 at every angle. Set to 0 to
    # disable both this and the motion gate below.
    liveness_min_planarity: float = 0.06  # NEEDS TUNING on real captures
    # Minimum observed turn before the planarity score carries information.
    # Scale is log face-aspect: ~0.015 at 10 deg of yaw, 0.035 at 15, 0.062 at
    # 20, independent of camera distance. 0.025 is ~13 deg, where a real face
    # scores ~0.10 against the 0.06 planarity floor; a 5 deg wobble reaches only
    # 0.009. The ceiling is set by left/right alternations, which fall back on a
    # distance-decaying cue and reach just 0.030 at 1.5m.
    liveness_min_view_change: float = 0.025
    # Face quality (liveness=true path only); relax to disable a check.
    face_blur_min_variance: float = 50.0
    face_brightness_min: float = 40.0
    face_brightness_max: float = 220.0
    face_min_side_px: float = 80.0
    # --- Challenge-response liveness (POST /v1/faces/liveness/challenge) ---
    # Fractions of frame *height*. The "far" band is the oval step, the
    # "near" band is the approach step.
    challenge_center_tolerance: float = 0.08
    challenge_fill_far_min: float = 0.30
    challenge_fill_far_max: float = 0.45
    challenge_fill_near_min: float = 0.60
    challenge_fill_near_max: float = 0.85
    challenge_min_scale_growth: float = 1.30
    max_image_side: int = 640
    max_upload_bytes: int = 5_000_000
    # Serves the built Angular app under /ui via a mount (mounts do not
    # appear in openapi.json, so this can never change the API's pinned
    # contract). Off by default: docker-compose publishes 8000 on all
    # interfaces, and this service has no auth layer in front of
    # DELETE /v1/faces, so an always-on UI would expose a one-click wipe.
    web_ui_enabled: bool = False
    web_ui_dist: str = "./web/dist/im-faceid-web/browser"
    embedding_dim: int = 512
    face_device: str = "auto"
    # Root log level, applied at server startup. INFO is the floor for the
    # per-request challenge line that docs/LIVENESS_API.md's tuning workflow
    # collects; WARNING silences it and every other logger.info() in the app.
    log_level: str = "INFO"

    @property
    def challenge_same_subject_max_distance(self) -> float:
        """Ceiling on cosine distance between the two challenge frames.

        Derived, not configured: it must move with face_match_threshold, or
        the challenge endpoint could accept a pair that /v1/faces/verify
        would call two different people.
        """
        return 1.0 - self.face_match_threshold

    @model_validator(mode="after")
    def _check_log_level(self) -> "Settings":
        """Reject an unrecognised level at startup rather than at first log.

        logging.basicConfig raises on a bad level name, which would surface
        as an opaque crash inside the lifespan. Naming the valid set here
        makes a typo in LOG_LEVEL say so.
        """
        valid = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
        if self.log_level.upper() not in valid:
            raise ValueError(
                f"LOG_LEVEL = {self.log_level!r} is not one of {list(valid)}"
            )
        return self

    @model_validator(mode="after")
    def _check_challenge_bands(self) -> "Settings":
        """Reject bands that no user could satisfy.

        Worst case: the user frames at the top of the far band. If even
        reaching the bottom of the near band from there does not produce
        min_scale_growth, the flow is unpassable by construction.

        This assumes both frames are captured at the same pixel height: the
        fill bands are normalised by each frame's own height, while
        scale_growth (FrameSequence.scale_growth) is a ratio of absolute
        bbox pixels. If the two frames differ in resolution or orientation,
        passing both fill bands no longer guarantees passing scale_growth.
        """
        if self.challenge_fill_far_max <= 0.0:
            raise ValueError("challenge_fill_far_max must be > 0")
        worst_case = self.challenge_fill_near_min / self.challenge_fill_far_max
        if worst_case < self.challenge_min_scale_growth:
            raise ValueError(
                "inconsistent challenge bands: "
                f"fill_near_min/fill_far_max = {worst_case:.3f} < "
                f"min_scale_growth = {self.challenge_min_scale_growth:.3f}"
            )
        ceiling = 1.0 - self.face_match_threshold
        if self.liveness_min_distance > ceiling:
            raise ValueError(
                "inconsistent challenge distance band: "
                f"LIVENESS_MIN_DISTANCE = {self.liveness_min_distance:.3f} > "
                f"1 - FACE_MATCH_THRESHOLD = {ceiling:.3f} "
                "(challenge_same_subject_max_distance); every challenge "
                "request would fail either inter_frame_distance or "
                "same_subject"
            )
        return self


def get_settings() -> Settings:
    return Settings()
