"""
End-to-end tests for the India DPDP PII protection policy template.

Builds a ContentFilterGuardrail from the patterns the template in
policy_templates.json declares, then checks that Indian identifiers are masked
and that prompts without them pass through unchanged.
"""

import json
from pathlib import Path

import pytest

from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
    ContentFilterGuardrail,
)
from litellm.types.guardrails import ContentFilterPattern

TEMPLATE_ID = "india-dpdp-pii-protection"
POLICY_TEMPLATES_PATH = Path(__file__).resolve().parents[6] / "policy_templates.json"


def _india_template():
    templates = json.loads(POLICY_TEMPLATES_PATH.read_text(encoding="utf-8"))
    return next(template for template in templates if template["id"] == TEMPLATE_ID)


def _india_guardrail():
    definitions = _india_template()["guardrailDefinitions"]
    patterns = [
        ContentFilterPattern(**pattern)
        for definition in definitions
        for pattern in definition["litellm_params"]["patterns"]
    ]
    return ContentFilterGuardrail(guardrail_name=TEMPLATE_ID, patterns=patterns)


async def _mask(text):
    result = await _india_guardrail().apply_guardrail(
        inputs={"texts": [text]},
        request_data={},
        input_type="request",
    )
    return result["texts"][0]


def test_template_enables_every_guardrail_it_defines():
    template = _india_template()
    defined = [definition["guardrail_name"] for definition in template["guardrailDefinitions"]]
    assert template["guardrails"] == defined
    assert template["templateData"]["guardrails_add"] == defined


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, identifier",
    [
        ("My Aadhaar number is 2345 6789 0123, please update my KYC.", "2345 6789 0123"),
        ("Aadhaar No: 9876-5432-1098", "9876-5432-1098"),
        ("aadhar card 345678901234 attached", "345678901234"),
        ("मेरा आधार नंबर 2345 6789 0123 है", "2345 6789 0123"),
        ("आधार संख्या: 234567890123", "234567890123"),
    ],
)
async def test_aadhaar_next_to_a_keyword_is_masked(text, identifier):
    output = await _mask(text)
    assert "[IN_AADHAAR_REDACTED]" in output
    assert identifier not in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Your order 2345 6789 0123 has shipped.",
        "Tracking id 234567890123, expected Friday.",
        "Aadhaar linking is optional on this form, and the invoice reference printed below is 234567890123.",
    ],
)
async def test_twelve_digit_number_without_an_aadhaar_keyword_is_left_alone(text):
    assert await _mask(text) == text


@pytest.mark.asyncio
async def test_pan_is_masked():
    output = await _mask("My PAN is ABCPE1234F, please file my return.")
    assert "[IN_PAN_REDACTED]" in output
    assert "ABCPE1234F" not in output


@pytest.mark.asyncio
async def test_kyc_message_with_several_identifiers_is_fully_masked():
    text = "KYC for Ravi: Aadhaar 2345 6789 0123, PAN ABCPE1234F, passport J8369854, email ravi@example.com"
    output = await _mask(text)
    assert output == (
        "KYC for Ravi: Aadhaar [IN_AADHAAR_REDACTED], PAN [IN_PAN_REDACTED], "
        "passport [PASSPORT_INDIA_REDACTED], email [EMAIL_REDACTED]"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "How do I link my Aadhaar with my PAN?",
        "What documents are accepted as proof of address in India?",
        "Explain the difference between a PAN and a TAN.",
    ],
)
async def test_prompts_without_identifiers_pass_through(text):
    assert await _mask(text) == text
