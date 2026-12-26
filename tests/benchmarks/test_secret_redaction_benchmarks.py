from typing import Final

import pytest

from litellm.litellm_core_utils.secret_redaction import redact_internal_details

DENSE_SHORT_PATH_PIECES: Final = "=/a" * 16_000


@pytest.mark.benchmark
@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
def test_redact_internal_details_on_dense_short_path_pieces(monkeypatch: pytest.MonkeyPatch, native: bool) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    assert redact_internal_details(DENSE_SHORT_PATH_PIECES) == DENSE_SHORT_PATH_PIECES
