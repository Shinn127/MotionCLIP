from __future__ import annotations

from typing import Iterable, List

try:
    import clip as openai_clip
except ImportError:
    openai_clip = None


def is_clip_available() -> bool:
    return openai_clip is not None


def require_clip():
    if openai_clip is None:
        raise ImportError(
            "The `clip` package is required for text/image conditioning. "
            "Install it with `pip install git+https://github.com/openai/CLIP.git`."
        )
    return openai_clip


def load_clip(model_name: str, device, jit: bool = False):
    clip_module = require_clip()
    return clip_module.load(model_name, device=device, jit=jit)


def tokenize_texts(texts: Iterable[str]):
    clip_module = require_clip()
    if isinstance(texts, str):
        texts = [texts]
    return clip_module.tokenize(list(texts))

