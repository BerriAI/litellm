import os
from typing import Final

from litellm.litellm_core_utils.tiktoken_cache_dir import BUNDLED_TOKENIZERS_DIR, use_litellm_tiktoken_cache_dir

filename: Final = BUNDLED_TOKENIZERS_DIR
custom_cache_dir: Final = os.getenv("CUSTOM_TIKTOKEN_CACHE_DIR")
cache_dir: Final = use_litellm_tiktoken_cache_dir()

import random
import time

import tiktoken

# Retry logic to handle race conditions when multiple processes try to create
# the tiktoken cache file simultaneously (common in parallel test execution on Windows)
_max_retries: Final = 5
_retry_delay: Final = 0.1  # Start with 100ms

for attempt in range(_max_retries):
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        break
    except (FileExistsError, OSError):
        if attempt == _max_retries - 1:
            # Last attempt, re-raise the exception
            raise
        # Exponential backoff with jitter to reduce collision probability
        delay = _retry_delay * (2.0**attempt) + random.uniform(0, 0.1)
        time.sleep(delay)
