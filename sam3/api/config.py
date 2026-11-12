"""Shared paths and environment-backed defaults for the inference service."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam3.pt"
VIDEO_DIR = Path(
    os.getenv("SAM3_VIDEO_DIR", str(Path.home() / ".cache" / "fastsam3" / "videos"))
).expanduser()


def get_checkpoint() -> Path:
    return Path(os.getenv("SAM3_CHECKPOINT", str(DEFAULT_CHECKPOINT))).expanduser()
