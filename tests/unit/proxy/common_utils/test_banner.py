import pytest

from litellm.proxy.common_utils.banner import LITELLM_BANNER, LITELLM_BANNER_ASCII, banner_for_encoding


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "cp437", "cp850", None])
def test_banner_for_encoding_keeps_the_block_banner_where_it_can_be_written(encoding: str | None):
    assert banner_for_encoding(encoding) is LITELLM_BANNER


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "latin-1", "not-a-real-codec"])
def test_banner_for_encoding_falls_back_to_ascii_where_the_block_banner_cannot_be_written(encoding: str):
    assert banner_for_encoding(encoding) is LITELLM_BANNER_ASCII
    assert LITELLM_BANNER_ASCII.isascii()
