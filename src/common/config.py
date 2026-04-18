from functools import lru_cache
from pathlib import Path
from typing import Any
import os
import yaml
from dotenv import load_dotenv

from src.common.paths import CONFIGS_DIR, project_root

load_dotenv(project_root() / ".env")


@lru_cache(maxsize=32)
def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIGS_DIR / name
    with path.open("r") as f:
        return yaml.safe_load(f)


def env(key: str, default: str | None = None) -> str:
    v = os.getenv(key, default)
    if v is None:
        raise RuntimeError(f"Missing env var: {key}")
    return v
