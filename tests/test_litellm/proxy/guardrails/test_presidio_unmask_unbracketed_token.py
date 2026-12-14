from litellm.proxy.guardrails.guardrail_hooks.presidio import _OPTIONAL_PresidioPIIMasking


def test_unmask_pii_text_restores_unbracketed_token():
    pii_tokens = {
        "<PERSON_1>": "Alice Johnson",
        "<EMAIL_ADDRESS_1>": "alice@example.com",
    }
    response_text = "Hello PERSON_1, I sent the confirmation to EMAIL_ADDRESS_1."
    assert (
        _OPTIONAL_PresidioPIIMasking._unmask_pii_text(response_text, pii_tokens)
        == "Hello Alice Johnson, I sent the confirmation to alice@example.com."
    )


def test_unmask_pii_text_mixed_bracketed_and_unbracketed_without_partial_collision():
    pii_tokens = {
        "<PERSON_1>": "Alice",
        "<PERSON_10>": "Bob",
    }
    response_text = "Assigned to <PERSON_1>, backup is PERSON_1, reviewer is PERSON_10."
    assert (
        _OPTIONAL_PresidioPIIMasking._unmask_pii_text(response_text, pii_tokens)
        == "Assigned to Alice, backup is Alice, reviewer is Bob."
    )


def test_unmask_pii_text_preserves_truncated_token_fallback():
    pii_tokens = {"<EMAIL_ADDRESS_1>": "alice@example.com"}
    truncated = "Contact me at <EMAIL_ADD"
    assert _OPTIONAL_PresidioPIIMasking._unmask_pii_text(truncated, pii_tokens) == "Contact me at alice@example.com"
