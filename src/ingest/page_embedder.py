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
        from src.common import transformers_compat  # noqa: F401  (patches transformers at import)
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
        self._restore_adapter_weights(dtype)

    def _restore_adapter_weights(self, dtype: "torch.dtype") -> None:
        """Work around transformers/peft 5.x not applying key_mapping to LoRA
        weights: the ColPali ``custom_text_proj`` LoRA A/B tensors live under
        ``base_model.model.custom_text_proj.*`` in the checkpoint, but the
        instantiated model expects them at ``custom_text_proj.*.default.*``.
        Without this rename, the projection LoRA delta is zero-initialized
        and retrieval quality silently degrades."""
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
        except ImportError:
            return

        try:
            adapter_path = hf_hub_download(self.model_name, "adapter_model.safetensors")
        except Exception as exc:
            log.warning("adapter_model.safetensors not available: %s", exc)
            return

        raw = load_file(adapter_path)
        renamed: dict[str, "torch.Tensor"] = {}
        for key, tensor in raw.items():
            if "custom_text_proj.lora_" not in key:
                continue
            new_key = key.replace("base_model.model.", "").replace(
                ".weight", ".default.weight"
            )
            renamed[new_key] = tensor.to(dtype)

        if not renamed:
            return

        missing, unexpected = self.model.load_state_dict(renamed, strict=False)
        stray = [k for k in missing if "custom_text_proj.lora_" in k]
        if stray or unexpected:
            log.warning("LoRA rename incomplete; missing=%s unexpected=%s", stray, unexpected)
        else:
            log.info("restored %d custom_text_proj LoRA tensors", len(renamed))

    @torch.no_grad()
    def embed_pages(self, image_paths: Sequence[Path]) -> list[np.ndarray]:
        vecs: list[np.ndarray] = []
        for i in range(0, len(image_paths), self.batch_size):
            batch = [Image.open(p).convert("RGB") for p in image_paths[i:i + self.batch_size]]
            inputs = self.processor.process_images(batch).to(self.device)
            inputs.pop("labels", None)
            out = self.model(**inputs)
            arr = out.to(torch.float32).cpu().numpy()
            for row in arr:
                vecs.append(row)
        return vecs

    @torch.no_grad()
    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]:
        inputs = self.processor.process_queries(list(queries)).to(self.device)
        inputs.pop("labels", None)
        out = self.model(**inputs)
        arr = out.to(torch.float32).cpu().numpy()
        return [row for row in arr]
