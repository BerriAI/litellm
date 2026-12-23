import os
from importlib import resources
from typing import Final

import litellm

BUNDLED_TOKENIZERS_DIR: Final = str(resources.files(litellm).joinpath("litellm_core_utils/tokenizers"))


def use_litellm_tiktoken_cache_dir() -> str:
    """Points tiktoken at `CUSTOM_TIKTOKEN_CACHE_DIR`, or at the bundled vocabulary files so it works offline (#1071)."""
    custom_cache_dir: Final = os.getenv("CUSTOM_TIKTOKEN_CACHE_DIR")
    if custom_cache_dir:
        os.makedirs(custom_cache_dir, exist_ok=True)
    cache_dir: Final = custom_cache_dir or BUNDLED_TOKENIZERS_DIR
    os.environ["TIKTOKEN_CACHE_DIR"] = cache_dir
    return cache_dir
