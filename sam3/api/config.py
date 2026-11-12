"""Environment loading and repository-relative paths for the inference service."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_environment(env_file=None):
    configured = env_file or os.environ.get("SAM3_ENV_FILE")
    path = (
        Path(configured).expanduser().resolve() if configured else PROJECT_ROOT / ".env"
    )
    if configured and not path.is_file():
        raise ValueError(f"Environment file does not exist: {path}")
    if path.is_file():
        load_dotenv(path, override=False)
        os.environ["SAM3_ENV_FILE"] = str(path)
    return path


def _resolve_path(value):
    path = Path(os.path.expandvars(value)).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def get_checkpoint():
    return _resolve_path(os.getenv("SAM3_CHECKPOINT", "checkpoints/sam3.pt"))


def get_video_dir():
    return _resolve_path(os.getenv("SAM3_VIDEO_DIR", "var/video_sessions"))
