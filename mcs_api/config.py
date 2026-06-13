from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path("model_output")
    base_url: str = os.getenv("MCS_BASE_URL", "").strip().rstrip("/")
    callback_url: str = os.getenv("MCS_CALLBACK_URL", "").strip()
    callback_token: str = os.getenv("MCS_CALLBACK_TOKEN", "").strip()
    model_version: str = os.getenv("MCS_MODEL_VERSION", "MCS_XGBOOST_V1").strip() or "MCS_XGBOOST_V1"
    callback_timeout_seconds: float = float(os.getenv("MCS_CALLBACK_TIMEOUT_SECONDS", "10"))


settings = Settings()
