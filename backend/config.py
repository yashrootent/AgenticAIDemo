from __future__ import annotations

ALLOWED_MODELS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (best quality)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (faster)",
}
DEFAULT_MODEL = "openai/gpt-oss-120b"
HEARTBEAT_SECONDS = 8.0
MAX_SEARCH_ITERATIONS = 6
MAX_TRACE_PREVIEW = 600


def validate_model(model: str) -> str:
    if model not in ALLOWED_MODELS:
        raise ValueError("Unsupported model. Select one of the models offered by the app.")
    return model

