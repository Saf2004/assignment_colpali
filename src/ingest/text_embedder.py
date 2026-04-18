import numpy as np
from sentence_transformers import SentenceTransformer

from src.common.config import load_yaml
from src.common.logging import get_logger

log = get_logger(__name__)


class TextEmbedder:
    def __init__(self, model_name: str | None = None):
        cfg = load_yaml("models.yaml")["text_embedder"]
        self.model_name = model_name or cfg["name"]
        self.normalize = cfg.get("normalize", True)
        self.dim: int = cfg["dim"]
        log.info("Loading text embedder: %s", self.model_name)
        self.model = SentenceTransformer(self.model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        return vecs
