import asyncio
import json
import logging
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Final

import httpx
import pytest

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

from litellm.proxy.guardrails.guardrail_hooks.azure import base
from litellm.proxy.guardrails.guardrail_hooks.azure.prompt_shield import (
    AzureContentSafetyPromptShieldGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.azure.text_moderation import (
    AzureContentSafetyTextModerationGuardrail,
)

GuardrailClass = type[AzureContentSafetyPromptShieldGuardrail] | type[AzureContentSafetyTextModerationGuardrail]
CapturingHandler = tuple[AsyncHTTPHandler, Sequence[httpx.Request]]

GUARDRAIL_CLASSES: Final = (
    AzureContentSafetyPromptShieldGuardrail,
    AzureContentSafetyTextModerationGuardrail,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
async def test_api_key_rides_the_subscription_key_header_and_mints_no_token(
    guardrail_class: GuardrailClass, api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    def _must_not_mint() -> str:
        raise AssertionError("Entra token minted despite api_key being set")

    guardrail: Final = guardrail_class(
        guardrail_name="azure-guard",
        api_base=api_base,
        api_key="secret-key",
        entra_token_provider=_must_not_mint,
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert len(sent) == 1
    assert sent[0].headers["Ocp-Apim-Subscription-Key"] == "secret-key"
    assert "authorization" not in sent[0].headers
    assert sent[0].headers["Content-Type"] == "application/json"


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
async def test_omitted_api_key_rides_an_entra_bearer_token(
    guardrail_class: GuardrailClass, api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    guardrail: Final = guardrail_class(
        guardrail_name="azure-guard",
        api_base=api_base,
        entra_token_provider=lambda: "entra-token",
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert len(sent) == 1
    assert sent[0].headers["Authorization"] == "Bearer entra-token"
    assert "ocp-apim-subscription-key" not in sent[0].headers
    assert sent[0].headers["Content-Type"] == "application/json"


@pytest.mark.asyncio
async def test_blank_api_key_is_treated_as_absent(api_base: str, capturing_handler: CapturingHandler) -> None:
    """An `os.environ/` api_key resolving to an empty string must reach Entra, not send a blank key."""
    handler, sent = capturing_handler

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        api_key="",
        entra_token_provider=lambda: "entra-token",
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].headers["Authorization"] == "Bearer entra-token"
    assert "ocp-apim-subscription-key" not in sent[0].headers


@pytest.mark.asyncio
async def test_token_minting_failure_reports_the_options_and_sends_nothing(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    def _fails() -> str:
        raise RuntimeError("no managed identity endpoint found")

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        entra_token_provider=_fails,
    )
    guardrail.async_handler = handler

    with pytest.raises(ValueError, match="no credential available") as exc_info:
        await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent == []
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_token_minting_failure_keeps_credential_detail_out_of_the_error(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    """azure-identity errors carry tenant and client ids, and this message reaches the API caller."""
    handler, _ = capturing_handler

    def _fails() -> str:
        raise RuntimeError("tenant 11111111-2222-3333-4444-555555555555 rejected the request")

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        entra_token_provider=_fails,
    )
    guardrail.async_handler = handler

    with pytest.raises(ValueError, match="no credential available") as exc_info:
        await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert "11111111-2222-3333-4444-555555555555" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_token_is_minted_off_the_event_loop_thread(api_base: str, capturing_handler: CapturingHandler) -> None:
    """Credential sources block: IMDS probes time out and the az CLI credential spawns a subprocess."""
    handler, _ = capturing_handler
    minting_threads: Final[list[int]] = []  # mutable-ok: callee-filled thread log

    def _record_thread() -> str:
        minting_threads.append(threading.get_ident())
        return "entra-token"

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        entra_token_provider=_record_thread,
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert len(minting_threads) == 1
    assert minting_threads[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_requests_waiting_on_a_failing_credential_share_one_worker_thread(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler
    minting: Final = threading.Event()
    release: Final = threading.Event()
    minting_threads: Final[list[int]] = []  # mutable-ok: callee-filled thread log

    def _fails_slowly() -> str:
        minting_threads.append(threading.get_ident())
        minting.set()
        release.wait(timeout=10)
        raise RuntimeError("no managed identity endpoint found")

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        entra_token_provider=_fails_slowly,
    )
    guardrail.async_handler = handler

    scans: Final = [
        asyncio.ensure_future(
            guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")
        )
        for _ in range(40)
    ]
    await asyncio.to_thread(minting.wait, 10)
    release.set()
    outcomes: Final = await asyncio.gather(*scans, return_exceptions=True)

    assert len(minting_threads) == 1
    assert all(isinstance(outcome, ValueError) for outcome in outcomes)
    assert sent == []


@pytest.mark.asyncio
async def test_a_cancelled_request_does_not_fail_the_others_waiting_on_the_same_token(
    api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler
    minting: Final = threading.Event()
    release: Final = threading.Event()

    def _mints_slowly() -> str:
        minting.set()
        release.wait(timeout=10)
        return "entra-token"

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        entra_token_provider=_mints_slowly,
    )
    guardrail.async_handler = handler

    first, second = (
        asyncio.ensure_future(
            guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")
        )
        for _ in range(2)
    )
    await asyncio.to_thread(minting.wait, 10)
    first.cancel()
    release.set()
    await second

    assert first.cancelled()
    assert [request.headers["authorization"] for request in sent] == ["Bearer entra-token"]


def test_default_credential_is_built_once_per_process(api_base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rebuilding it per request costs a fresh credential and token round trip on every scan."""
    builds: Final[list[str]] = []  # mutable-ok: callee-filled scope log

    def _build(azure_scope: str) -> Callable[[], str]:
        builds.append(azure_scope)
        return lambda: "entra-token"

    monkeypatch.setattr(base, "get_azure_ad_token_provider", _build)
    monkeypatch.delenv("AZURE_SCOPE", raising=False)

    first: Final = AzureContentSafetyPromptShieldGuardrail(guardrail_name="azure-guard", api_base=api_base)
    second: Final = AzureContentSafetyTextModerationGuardrail(guardrail_name="azure-guard-2", api_base=api_base)

    assert first.api_key is None
    assert second.api_key is None
    assert builds == ["https://cognitiveservices.azure.com/.default"]


@pytest.mark.asyncio
async def test_azure_scope_env_sets_the_token_audience_for_sovereign_clouds(
    capturing_handler: CapturingHandler, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler, sent = capturing_handler
    monkeypatch.setenv("AZURE_SCOPE", "https://cognitiveservices.azure.us/.default")
    monkeypatch.setattr(base, "get_azure_ad_token_provider", lambda azure_scope: lambda: f"token-for:{azure_scope}")

    guardrail: Final = AzureContentSafetyTextModerationGuardrail(
        guardrail_name="azure-guard", api_base="https://contoso.cognitiveservices.azure.us"
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].url.host == "contoso.cognitiveservices.azure.us"
    assert sent[0].headers["Authorization"] == "Bearer token-for:https://cognitiveservices.azure.us/.default"


@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
def test_keyless_guardrail_names_the_missing_dependency_at_startup(
    guardrail_class: GuardrailClass, api_base: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "azure", None)

    with pytest.raises(ValueError, match="azure-identity"):
        guardrail_class(guardrail_name="azure-guard", api_base=api_base)


@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
@pytest.mark.parametrize("build_error", [KeyError("AZURE_CLIENT_ID"), AttributeError("NoSuchCredential")])
def test_keyless_guardrail_with_an_unbuildable_credential_is_a_skippable_config_error(
    guardrail_class: GuardrailClass,
    build_error: Exception,
    api_base: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _cannot_build(azure_scope: str) -> Callable[[], str]:
        raise build_error

    monkeypatch.setattr(base, "get_azure_ad_token_provider", _cannot_build)

    with (
        caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"),
        pytest.raises(ValueError, match="could not build a Microsoft Entra credential") as exc_info,
    ):
        guardrail_class(guardrail_name="azure-guard", api_base=api_base)

    assert str(build_error.args[0]) not in str(exc_info.value)
    assert [record.exc_info[1] for record in caplog.records if record.exc_info] == [build_error]


@pytest.mark.asyncio
async def test_api_key_guardrail_never_reaches_azure_identity(
    api_base: str, capturing_handler: CapturingHandler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """azure-identity ships in the proxy extra, so a key-based deployment must not depend on it."""
    handler, sent = capturing_handler
    monkeypatch.setitem(sys.modules, "azure", None)

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=api_base,
        api_key="secret-key",
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].headers["Ocp-Apim-Subscription-Key"] == "secret-key"


@pytest.mark.parametrize(
    "bad_api_base",
    [
        "http://contoso.cognitiveservices.azure.com",
        "https://contoso.cognitiveservices.azure.com.attacker.example",
        "https://attacker.example",
        "https://australiaeast.api.cognitive.microsoft.com",
        "https://attacker.example\\@contoso.cognitiveservices.azure.com",
        "https://user:pass@contoso.cognitiveservices.azure.com",
    ],
)
def test_keyless_guardrail_refuses_a_non_azure_destination(bad_api_base: str) -> None:
    """The Entra token covers every Cognitive Services resource the identity can reach, so a
    typo or a hijacked host would receive far more than one resource's key would give away."""
    with pytest.raises(ValueError, match="refusing to send a Microsoft Entra token") as exc_info:
        AzureContentSafetyPromptShieldGuardrail(guardrail_name="azure-guard", api_base=bad_api_base)

    assert "api_key" in str(exc_info.value)


@pytest.mark.parametrize(
    "good_api_base",
    [
        "https://contoso.cognitiveservices.azure.com",
        "https://contoso.privatelink.cognitiveservices.azure.com",
        "https://contoso.services.ai.azure.com",
        "https://contoso.cognitiveservices.azure.us",
    ],
)
def test_keyless_guardrail_accepts_azure_content_safety_endpoints(good_api_base: str) -> None:
    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base=good_api_base,
        entra_token_provider=lambda: "entra-token",
    )

    assert guardrail.api_base == good_api_base


@pytest.mark.asyncio
async def test_api_key_guardrail_may_use_any_destination(capturing_handler: CapturingHandler) -> None:
    """A key is scoped to one resource, so gateways and test doubles stay reachable with one."""
    handler, sent = capturing_handler

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base="https://gateway.internal.example",
        api_key="secret-key",
    )
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].headers["Ocp-Apim-Subscription-Key"] == "secret-key"


@pytest.mark.asyncio
async def test_clearing_api_key_cannot_send_a_token_to_a_non_azure_destination(
    capturing_handler: CapturingHandler,
) -> None:
    """A guardrail admitted on its api_key must not start minting tokens for that same host."""
    handler, sent = capturing_handler

    guardrail: Final = AzureContentSafetyPromptShieldGuardrail(
        guardrail_name="azure-guard",
        api_base="https://gateway.internal.example",
        api_key="secret-key",
        entra_token_provider=lambda: "entra-token",
    )
    guardrail.async_handler = handler
    guardrail.update_in_memory_litellm_params({"api_key": None})

    with pytest.raises(ValueError, match="refusing to send a Microsoft Entra token"):
        await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
async def test_positional_name_key_and_endpoint_still_authenticate_with_the_key(
    guardrail_class: GuardrailClass, api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler

    guardrail: Final = guardrail_class("azure-guard", "secret-key", api_base)
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": ["hello"]}, request_data={}, input_type="request")

    assert sent[0].url.host == "contoso.cognitiveservices.azure.com"
    assert sent[0].headers["Ocp-Apim-Subscription-Key"] == "secret-key"


@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
def test_guardrail_without_an_endpoint_is_refused(guardrail_class: GuardrailClass) -> None:
    with pytest.raises(ValueError, match="api_base is required"):
        guardrail_class(guardrail_name="azure-guard", api_key="secret-key")


GREEN_CIRCLE: Final = "\U0001f7e2"


def _utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _scanned_text(request: httpx.Request) -> str:
    body: Final = json.loads(request.content)
    scanned: Final = body["userPrompt"] if "userPrompt" in body else body["text"]
    assert isinstance(scanned, str)
    return scanned


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_class", GUARDRAIL_CLASSES)
@pytest.mark.parametrize(
    "text",
    [
        pytest.param("a" * 9941 + GREEN_CIRCLE * 30, id="one-word-over-limit-only-in-utf16"),
        pytest.param(("synthetic words " + GREEN_CIRCLE + " ") * 700, id="many-words-with-emoji"),
        pytest.param(GREEN_CIRCLE * 10000, id="all-emoji"),
    ],
)
async def test_no_scan_sent_to_azure_exceeds_its_utf16_limit(
    guardrail_class: GuardrailClass, text: str, api_base: str, capturing_handler: CapturingHandler
) -> None:
    handler, sent = capturing_handler
    guardrail: Final = guardrail_class(guardrail_name="azure-guard", api_base=api_base, api_key="secret-key")
    guardrail.async_handler = handler

    await guardrail.apply_guardrail(inputs={"texts": [text]}, request_data={}, input_type="request")

    scanned: Final = tuple(_scanned_text(request) for request in sent)
    assert "".join(scanned) == text
    assert max(_utf16_units(chunk) for chunk in scanned) <= base.AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH


def test_text_exactly_at_the_utf16_limit_is_sent_whole() -> None:
    text: Final = "a" * 9940 + GREEN_CIRCLE * 30

    assert base.AzureGuardrailBase.split_text_by_words(text, base.AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH) == [text]


@pytest.mark.parametrize(
    ("text", "max_length", "expected"),
    [
        pytest.param(GREEN_CIRCLE * 5, 5, [GREEN_CIRCLE * 2, GREEN_CIRCLE * 2, GREEN_CIRCLE], id="odd-limit-all-emoji"),
        pytest.param("ab" + GREEN_CIRCLE + "cd", 3, ["ab", GREEN_CIRCLE + "c", "d"], id="emoji-cannot-straddle-a-cut"),
        pytest.param("abcd " + GREEN_CIRCLE * 2, 4, ["abcd", " ", GREEN_CIRCLE * 2], id="word-boundary-counts-utf16"),
    ],
)
def test_chunks_are_cut_by_utf16_units_without_splitting_a_character(
    text: str, max_length: int, expected: list[str]
) -> None:
    assert base.AzureGuardrailBase.split_text_by_words(text, max_length) == expected
