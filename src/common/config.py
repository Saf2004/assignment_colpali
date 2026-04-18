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
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config {name} did not parse to a dict (got {type(data).__name__})")
    return data


def env(key: str, default: str | None = None) -> str:
    v = os.getenv(key, default)
    if v is None:
        raise RuntimeError(f"Missing env var: {key}")
    return v
