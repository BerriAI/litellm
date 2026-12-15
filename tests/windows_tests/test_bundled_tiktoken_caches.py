import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
import tiktoken.load
from tiktoken_ext import openai_public

import litellm.litellm_core_utils.default_encoding as default_encoding

BUNDLED_TOKENIZERS: Final = Path(default_encoding.filename)


def _refuse_download(blobpath: str) -> bytes:
    raise AssertionError(f"tiktoken rejected the bundled cache and tried to download {blobpath}")


@pytest.mark.parametrize(
    "load_encoding",
    [openai_public.cl100k_base, openai_public.o200k_base, openai_public.p50k_base],
    ids=["cl100k_base", "o200k_base", "p50k_base"],
)
def test_bundled_tiktoken_cache_loads_without_a_download(
    load_encoding: Callable[[], dict[str, object]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_copy: Final = tmp_path / "tokenizers"
    shutil.copytree(BUNDLED_TOKENIZERS, cache_copy)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_copy))
    monkeypatch.setattr(tiktoken.load, "read_file", _refuse_download)

    assert load_encoding()["mergeable_ranks"]
