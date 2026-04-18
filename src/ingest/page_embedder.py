from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from src.common.config import load_yaml
from src.common.logging import get_logger

log = get_logger(__name__)


def _device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class PageEmbedder:
    def __init__(self, model_name: str | None = None):
        from colpali_engine.models import ColPali, ColPaliProcessor

        cfg = load_yaml("models.yaml")["page_embedder"]
        self.model_name = model_name or cfg["name"]
        self.device = _device()
        dtype = torch.float16 if cfg.get("dtype") == "float16" else torch.float32
        self.batch_size = int(cfg.get("batch_size", 2))

        log.info("Loading ColPali: %s on %s", self.model_name, self.device)
        self.model = ColPali.from_pretrained(
            self.model_name, torch_dtype=dtype, device_map=self.device
        ).eval()
        self.processor = ColPaliProcessor.from_pretrained(self.model_name)
        self.patch_dim = 128

    @torch.no_grad()
    def embed_pages(self, image_paths: Sequence[Path]) -> list[np.ndarray]:
        vecs: list[np.ndarray] = []
        for i in range(0, len(image_paths), self.batch_size):
            batch = [Image.open(p).convert("RGB") for p in image_paths[i:i + self.batch_size]]
            inputs = self.processor.process_images(batch).to(self.device)
            out = self.model(**inputs)
            arr = out.to(torch.float32).cpu().numpy()
            for row in arr:
                vecs.append(row)
        return vecs

    @torch.no_grad()
    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]:
        inputs = self.processor.process_queries(list(queries)).to(self.device)
        out = self.model(**inputs)
        arr = out.to(torch.float32).cpu().numpy()
        return [row for row in arr]
