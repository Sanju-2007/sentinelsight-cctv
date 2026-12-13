"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repository root (two levels above backend/app/core/config.py -> backend -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEV_SECRET_KEY = "change-this-development-secret-key-before-deployment"


class Settings(BaseSettings):
    """Typed configuration for the CCTV surveillance backend."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "SentinelSight AI CCTV Platform"
    APP_ENV: str = "development"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True
    DISPLAY_TIMEZONE: str = "Asia/Kolkata"

    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    SECRET_KEY: str = DEFAULT_DEV_SECRET_KEY
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    AUTH_REQUIRED: bool = False
    AUTH_LOGIN_MAX_ATTEMPTS: int = 10
    AUTH_LOGIN_WINDOW_SECONDS: int = 300

    @model_validator(mode="after")
    def validate_security_defaults(self) -> "Settings":
        """Refuse insecure defaults when APP_ENV is staging or production."""
        if self.APP_ENV.lower() in {"production", "prod", "staging"}:
            if (
                self.SECRET_KEY == DEFAULT_DEV_SECRET_KEY
                or len(self.SECRET_KEY.strip()) < 32
            ):
                raise ValueError(
                    "Production/staging deployments require a strong SECRET_KEY (>= 32 chars)."
                )
            if not self.AUTH_REQUIRED:
                raise ValueError(
                    "Production/staging deployments require AUTH_REQUIRED=true."
                )
            if self.DEBUG:
                raise ValueError(
                    "Production/staging deployments must set DEBUG=false."
                )
        return self

    DATABASE_URL: str = (
        "postgresql+asyncpg://cctv_admin:change_me_in_env@127.0.0.1:5432/cctv_surveillance"
    )
    DATABASE_SYNC_URL: str = (
        "postgresql+psycopg://cctv_admin:change_me_in_env@127.0.0.1:5432/cctv_surveillance"
    )
    TEST_DATABASE_URL: str = (
        "postgresql+asyncpg://cctv_admin:change_me_in_env@127.0.0.1:5432/cctv_surveillance_test"
    )

    REDIS_URL: str = "redis://127.0.0.1:6379/0"

    STORAGE_ROOT: str = str(REPO_ROOT / "storage")
    STORAGE_BACKEND: str = "local"  # local | minio
    MINIO_ENDPOINT: str = ""
    MINIO_ACCESS_KEY: str = ""
    MINIO_SECRET_KEY: str = ""
    MINIO_BUCKET: str = "sentinelsight-evidence"
    SNAPSHOT_DIR: str = str(REPO_ROOT / "storage" / "snapshots")
    CLIP_DIR: str = str(REPO_ROOT / "storage" / "clips")
    UPLOAD_DIR: str = str(REPO_ROOT / "storage" / "uploads")
    EVIDENCE_RETENTION_DAYS: int = 30
    MAX_UPLOAD_SIZE_MB: int = 500
    ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    COMPUTE_DEVICE: str = "cpu"
    TARGET_INFERENCE_FPS: int = 5
    FRAME_QUEUE_MAX_SIZE: int = 32
    RTSP_RECONNECT_MAX_DELAY_SEC: int = 15
    ALLOW_NON_COMMERCIAL_MODELS: bool = False

    DETECTOR_PROVIDER: str = "rtdetrv2"
    DETECTOR_MODEL_ID: str = "PekingU/rtdetr_v2_r18vd"
    DETECTOR_MODEL_REVISION: str = ""
    DETECTOR_CONFIDENCE_THRESHOLD: float = 0.45
    DETECTOR_CUSTOM_CLASSES_PATH: str = ""
    DETECTOR_AUTO_LOAD: bool = False

    FACE_DETECTOR_MODEL_ID: str = "KlingTeam/LivePortrait"
    FACE_DETECTOR_MODEL_REVISION: str = ""
    FACE_DETECTOR_MODEL_PATH: str = ""
    FACE_DETECTOR_SHA256: str = ""
    FACE_DETECTOR_CONFIDENCE_THRESHOLD: float = 0.45
    FACE_DETECTOR_AUTO_LOAD: bool = False

    TRACKER_PROVIDER: str = "bytetrack"
    TRACKER_HIGH_THRESH: float = 0.50
    TRACKER_LOW_THRESH: float = 0.15
    TRACKER_NEW_THRESH: float = 0.55
    TRACKER_MATCH_THRESH: float = 0.25
    TRACKER_BUFFER_FRAMES: int = 15
    TRACKER_CROSS_CAMERA_MATCHING: bool = False

    POSE_PROVIDER: str = "rtmpose_onnx"
    POSE_MODEL_PATH: str = ""
    POSE_KEYPOINT_CONF_THRESHOLD: float = 0.35

    ACTION_PROVIDER: str = "videomae"
    ACTION_MODEL_ID: str = "MCG-NJU/videomae-base-finetuned-kinetics"
    ACTION_MODEL_REVISION: str = ""
    ACTION_MODEL_FINE_TUNED: bool = False
    ACTION_CLIP_FRAMES: int = 16
    ACTION_CONFIDENCE_THRESHOLD: float = 0.25

    EVENT_DEDUP_WINDOW_SECONDS: int = 60
    PRE_EVENT_SECONDS: float = 3.0
    POST_EVENT_SECONDS: float = 3.0
    FACE_BLUR_THUMBNAILS: bool = True

    LLM_PROVIDER: str = "none"
    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL_NAME: str = "Qwen/Qwen3-8B"

    def ensure_storage_dirs(self) -> None:
        """Create local development storage directories if missing."""
        for raw_path in (
            self.STORAGE_ROOT,
            self.SNAPSHOT_DIR,
            self.CLIP_DIR,
            self.UPLOAD_DIR,
        ):
            path = Path(raw_path)
            if not path.is_absolute():
                path = REPO_ROOT / path
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
