"""
Test Indian PII regex patterns (Aadhaar number and PAN).
"""

import pytest

from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.patterns import (
    get_compiled_pattern,
)

PAN_HOLDER_TYPES = "ABCFGHJLPT"


@pytest.mark.parametrize(
    "text",
    [
        "234567890123",
        "2345 6789 0123",
        "2345-6789-0123",
        "Aadhaar: 9876 5432 1098.",
    ],
)
def test_aadhaar_layouts_match(text):
    assert get_compiled_pattern("in_aadhaar").search(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "2345 6789-0123",
        "2345  6789  0123",
        "23456789012",
        "2345678901234",
        "234 5678 90123",
    ],
)
def test_aadhaar_rejects_bad_grouping_and_length(text):
    assert get_compiled_pattern("in_aadhaar").search(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "VID 2345 6789 0123 4567",
        "card 9999 2345 6789 0123",
    ],
)
def test_aadhaar_does_not_match_part_of_a_longer_grouped_number(text):
    assert get_compiled_pattern("in_aadhaar").search(text) is None


@pytest.mark.parametrize("holder_type", list(PAN_HOLDER_TYPES))
def test_pan_matches_every_holder_type(holder_type):
    pan = f"ABC{holder_type}E1234F"
    match = get_compiled_pattern("in_pan").search(f"PAN {pan} on file")
    assert match is not None
    assert match.group() == pan


@pytest.mark.parametrize(
    "holder_type",
    [letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if letter not in PAN_HOLDER_TYPES],
)
def test_pan_rejects_unknown_holder_type(holder_type):
    assert get_compiled_pattern("in_pan").search(f"ABC{holder_type}E1234F") is None


@pytest.mark.parametrize(
    "text",
    [
        "ABCPE0000F",
        "ABCPE1234",
        "ABCPE12345",
        "ABCPE1234FG",
        "XABCPE1234F",
        "ABCP1234F",
        "1BCPE1234F",
    ],
)
def test_pan_rejects_malformed_values(text):
    assert get_compiled_pattern("in_pan").search(text) is None
