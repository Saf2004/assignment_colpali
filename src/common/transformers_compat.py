"""
Compatibility shim for transformers >=5.5 where loading a PEFT LoRA adapter
on non-MoE VLMs (PaliGemma -> ``llava``, Qwen2.5-VL -> ``qwen2_vl``, Gemma3,
InternVL, Mistral3, Llava-Next, etc.) raises KeyError inside
``_convert_peft_config_moe`` because those base types are listed in
``_MODEL_TO_CONVERSION_PATTERN`` but not in ``_MOE_TARGET_MODULE_MAPPING``.

The original function also unconditionally coerces ``target_modules`` to a
set, which mangles the regex-string target_modules used by every non-MoE
LoRA adapter (e.g. ``"q_proj"`` becomes ``{"q", "_", "p", "r", "o", "j"}``).

Fix: replace ``_convert_peft_config_moe`` with a guarded wrapper that only
calls the original when the resolved base type is actually an MoE type
present in the target mapping. For every other model, the PEFT config is
returned unchanged.

Import before any ``from_pretrained`` that loads a LoRA adapter on top of
a llava-family base.
"""
from __future__ import annotations

from transformers.integrations import peft as _peft_integ

_PATCHED_ATTR = "_multimodal_rag_moe_patched"


def apply() -> None:
    if getattr(_peft_integ, _PATCHED_ATTR, False):
        return
    original = _peft_integ._convert_peft_config_moe

    def guarded(peft_config, model_type: str):
        pattern = getattr(_peft_integ, "_MODEL_TO_CONVERSION_PATTERN", {})
        moe_map = getattr(_peft_integ, "_MOE_TARGET_MODULE_MAPPING", {})
        base_type = pattern.get(model_type)
        if base_type is None or base_type not in moe_map:
            return peft_config
        return original(peft_config, model_type)

    _peft_integ._convert_peft_config_moe = guarded
    setattr(_peft_integ, _PATCHED_ATTR, True)


apply()
