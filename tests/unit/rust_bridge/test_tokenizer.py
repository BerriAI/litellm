import os
import sys
from pathlib import Path
from typing import Final
from unittest.mock import patch

import pytest
import tiktoken
from tokenizers import Tokenizer

from litellm.litellm_core_utils.tokenizer import HuggingFaceTokenizer, OpenAIEncoding
from litellm.rust_bridge import tokenizer
from litellm.utils import claude_json_str
from tests.unit.litellm_core_utils.test_decode_special_tokens import TOKENIZER_JSON

TEXTS: Final = ("hello <|endoftext|> world", "café 漢字 🙂", "  def f():\n    return 1\n", "<SOS>hello<EOT> again")


@pytest.mark.parametrize("name", ("cl100k_base", "o200k_base"))
@pytest.mark.parametrize("text", TEXTS)
def test_native_encoding_matches_tiktoken(name: str, text: str) -> None:
    native: Final = tokenizer.native_encoding(name)
    if native is None:
        pytest.skip("native extension is not built")
    encoding: Final = OpenAIEncoding.wrap(native)
    reference: Final = tiktoken.get_encoding(name)

    ids: Final = encoding.encode(text, disallowed_special=())
    assert ids == reference.encode(text, disallowed_special=())
    assert encoding.decode(ids) == reference.decode(ids)


@pytest.mark.parametrize("text", TEXTS)
def test_native_anthropic_tokenizer_matches_python(text: str) -> None:
    native: Final = tokenizer.native_anthropic()
    if native is None:
        pytest.skip("native extension is not built")
    reference: Final = Tokenizer.from_str(claude_json_str)

    ids: Final = HuggingFaceTokenizer(native).encode(text).ids
    assert ids == reference.encode(text).ids
    assert HuggingFaceTokenizer(native).decode(ids) == reference.decode(ids)


def test_native_custom_tokenizer_matches_python() -> None:
    factory: Final = tokenizer.TOKENIZER.load()
    if factory is None:
        pytest.skip("native extension is not built")
    native: Final = HuggingFaceTokenizer(factory.from_json(TOKENIZER_JSON))
    reference: Final = Tokenizer.from_str(TOKENIZER_JSON)

    assert native.encode("Hello World").ids == reference.encode("Hello World").ids
    assert native.decode(reference.encode("Hello World").ids) == reference.decode(reference.encode("Hello World").ids)


def test_python_tokenizer_missing_dependency_is_actionable() -> None:
    with patch.dict("sys.modules", {"tokenizers": None}):
        with pytest.raises(ImportError, match="pip install tokenizers") as error:
            tokenizer._python_tokenizer()
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name == "tokenizers"


def test_python_tokenizer_factory_preserves_installed_interface() -> None:
    result: Final = tokenizer._python_tokenizer().from_str(TOKENIZER_JSON)
    assert result.encode("Hello World").ids == Tokenizer.from_str(TOKENIZER_JSON).encode("Hello World").ids


def test_python_tokenizer_preserves_unrelated_import_failure() -> None:
    failure: Final = ModuleNotFoundError("broken tokenizer installation", name="unrelated_dependency")
    with patch("builtins.__import__", side_effect=failure):
        with pytest.raises(ModuleNotFoundError) as error:
            tokenizer._python_tokenizer()
    assert error.value is failure


def test_python_encoding_loads_only_the_requested_vocabulary() -> None:
    real_get_encoding: Final = tiktoken.get_encoding
    loaded: Final[list[str]] = []

    def recording_get_encoding(name: str) -> tiktoken.Encoding:
        loaded.append(name)
        return real_get_encoding(name)

    unloaded_default: Final = {"litellm.litellm_core_utils.default_encoding": None}
    with patch.dict("sys.modules", unloaded_default), patch("tiktoken.get_encoding", recording_get_encoding):
        del sys.modules["litellm.litellm_core_utils.default_encoding"]
        encoding: Final = tokenizer._python_encoding("o200k_base")

    assert (encoding.name, loaded) == ("o200k_base", ["o200k_base"])


def test_python_encoding_reads_a_non_default_vocabulary_from_the_configured_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir: Final = str(tmp_path / "vocabularies")
    monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", cache_dir)
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    cache_dirs_at_load: Final[list[str | None]] = []

    def recording_get_encoding(name: str) -> str:
        cache_dirs_at_load.append(os.environ.get("TIKTOKEN_CACHE_DIR"))
        return name

    with patch("tiktoken.get_encoding", recording_get_encoding):
        tokenizer._python_encoding("o200k_base")

    assert cache_dirs_at_load == [cache_dir]
