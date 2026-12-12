"""Classification matrix for upstream OAuth/DCR rejections: who is blamed depends only on the §5.2
code and whose credentials the gateway presented, never on the upstream's HTTP status."""

from typing import Final

import httpx
import pytest

from litellm.proxy.mcp_server.faults.classify import (
    classify_upstream_dcr_rejection,
    classify_upstream_token_rejection,
)
from litellm.proxy.mcp_server.faults.types import (
    CallerRejected,
    GatewayRejected,
    UpstreamProtocolFault,
    UpstreamRegistrationRefused,
    UpstreamReportedFault,
)


def _response(status_code: int, *, json_body: object = None, text_body: str = "", headers: dict = None) -> httpx.Response:
    request = httpx.Request("POST", "https://idp.example.com/token")
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, request=request)
    return httpx.Response(status_code, text=text_body, headers=headers or {}, request=request)


def test_caller_fault_code_classifies_as_caller_rejected_regardless_of_status():
    fault = classify_upstream_token_rejection(
        _response(500, json_body={"error": "invalid_grant", "error_description": "Code expired."}),
        credential_source="gateway_stored",
        log_context="srv",
    )
    assert isinstance(fault, CallerRejected)
    assert fault.code == "invalid_grant"
    assert fault.description == "Code expired."


def test_credential_code_with_gateway_stored_credentials_indicts_gateway():
    fault = classify_upstream_token_rejection(
        _response(401, json_body={"error": "invalid_client", "error_description": "not found"}),
        credential_source="gateway_stored",
        log_context="srv",
    )
    assert isinstance(fault, GatewayRejected)
    assert fault.code == "invalid_client"


def test_credential_code_with_caller_supplied_credentials_stays_caller_fault():
    fault = classify_upstream_token_rejection(
        _response(401, json_body={"error": "invalid_client"}),
        credential_source="caller_supplied",
        log_context="srv",
    )
    assert isinstance(fault, CallerRejected)
    assert fault.code == "invalid_client"


def test_unknown_code_relays_as_caller_rejected():
    fault = classify_upstream_token_rejection(
        _response(400, json_body={"error": "slow_down", "error_description": "Polling too fast."}),
        credential_source="gateway_stored",
        log_context="srv",
    )
    assert isinstance(fault, CallerRejected)
    assert fault.code == "slow_down"


def test_body_without_error_field_is_protocol_fault():
    fault = classify_upstream_token_rejection(
        _response(404, text_body="<html>not here</html>"),
        credential_source="gateway_stored",
        log_context="srv",
    )
    assert isinstance(fault, UpstreamProtocolFault)
    assert fault.note == "upstream token endpoint returned HTTP 404"


def test_unreadable_body_is_protocol_fault_not_exception():
    unreadable = httpx.Response(
        400,
        stream=httpx.ByteStream(b"\x1f\x8bnot-gzip"),
        headers={"content-encoding": "gzip"},
        request=httpx.Request("POST", "https://idp.example.com/token"),
    )
    fault = classify_upstream_token_rejection(unreadable, credential_source="gateway_stored", log_context="srv")
    assert isinstance(fault, UpstreamProtocolFault)


def test_wire_fields_are_bounded():
    fault = classify_upstream_token_rejection(
        _response(400, json_body={"error": "invalid_request", "error_description": "x" * 5000}),
        credential_source="gateway_stored",
        log_context="srv",
    )
    assert isinstance(fault, CallerRejected)
    assert len(fault.description) == 500


def test_dcr_rejection_with_rfc7591_code_is_caller_rejected():
    fault = classify_upstream_dcr_rejection(
        _response(400, json_body={"error": "invalid_redirect_uri", "error_description": "not allowed"}),
        log_context="srv",
    )
    assert isinstance(fault, CallerRejected)
    assert fault.code == "invalid_redirect_uri"


def test_dcr_rejection_without_code_is_protocol_fault():
    fault = classify_upstream_dcr_rejection(_response(500, text_body="<html>trace</html>"), log_context="srv")
    assert isinstance(fault, UpstreamProtocolFault)
    assert fault.note == "upstream registration failed with HTTP 500"


def test_upstream_self_blame_codes_stay_upstream_faults():
    fault = classify_upstream_token_rejection(
        _response(400, json_body={"error": "server_error", "error_description": "boom"}),
        credential_source="caller_supplied",
        log_context="srv",
    )
    assert isinstance(fault, UpstreamReportedFault)
    assert fault.code == "server_error"


def test_temporarily_unavailable_is_upstream_fault():
    fault = classify_upstream_token_rejection(
        _response(503, json_body={"error": "temporarily_unavailable"}),
        credential_source="gateway_stored",
        log_context="srv",
    )
    assert isinstance(fault, UpstreamReportedFault)
    assert fault.code == "temporarily_unavailable"


def test_invalid_target_is_gateway_fault_even_with_caller_credentials():
    fault = classify_upstream_token_rejection(
        _response(400, json_body={"error": "invalid_target"}),
        credential_source="caller_supplied",
        log_context="srv",
    )
    assert isinstance(fault, GatewayRejected)
    assert fault.code == "invalid_target"


def test_dcr_server_error_code_is_not_blamed_on_caller():
    fault = classify_upstream_dcr_rejection(
        _response(500, json_body={"error": "server_error"}),
        log_context="srv",
    )
    assert isinstance(fault, UpstreamReportedFault)


@pytest.mark.parametrize("status_code", [401, 403])
@pytest.mark.parametrize("body", ["Forbidden", '<html>private upstream details</html>', '{"error": ""}', '{"error": 12}'])
def test_dcr_access_refusal_without_oauth_error(status_code: int, body: str) -> None:
    fault: Final = classify_upstream_dcr_rejection(_response(status_code, text_body=body), log_context="srv")
    assert isinstance(fault, UpstreamRegistrationRefused)
    assert fault.status_code == status_code


@pytest.mark.parametrize("status_code", [401, 403])
def test_dcr_access_refusal_preserves_oauth_error(status_code: int) -> None:
    fault: Final = classify_upstream_dcr_rejection(
        _response(status_code, json_body={"error": "invalid_redirect_uri", "error_description": "not allowed"}),
        log_context="srv",
    )
    assert fault == CallerRejected(code="invalid_redirect_uri", description="not allowed")


@pytest.mark.parametrize("status_code", [401, 403])
def test_token_access_refusal_remains_protocol_fault(status_code: int) -> None:
    fault: Final = classify_upstream_token_rejection(
        _response(status_code, text_body="Forbidden"), credential_source="gateway_stored", log_context="srv"
    )
    assert isinstance(fault, UpstreamProtocolFault)


def test_unauthorized_client_on_refresh_with_gateway_stored_credentials_asks_the_caller_to_reauthorize():
    fault = classify_upstream_token_rejection(
        _response(403, json_body={"error": "unauthorized_client", "error_description": "refresh_token is invalid"}),
        credential_source="gateway_stored",
        log_context="srv",
        grant_type="refresh_token",
    )
    assert isinstance(fault, CallerRejected)
    assert (fault.code, fault.description) == ("invalid_grant", "refresh_token is invalid")


@pytest.mark.parametrize(
    ("code", "grant_type"),
    [("unauthorized_client", "authorization_code"), ("invalid_client", "refresh_token")],
)
def test_gateway_credential_rejection_outside_the_refresh_grant_still_indicts_gateway(code: str, grant_type: str):
    fault = classify_upstream_token_rejection(
        _response(401, json_body={"error": code}),
        credential_source="gateway_stored",
        log_context="srv",
        grant_type=grant_type,
    )
    assert isinstance(fault, GatewayRejected)
    assert fault.code == code


def test_unauthorized_client_on_refresh_with_caller_supplied_credentials_relays_unchanged():
    fault = classify_upstream_token_rejection(
        _response(403, json_body={"error": "unauthorized_client"}),
        credential_source="caller_supplied",
        log_context="srv",
        grant_type="refresh_token",
    )
    assert isinstance(fault, CallerRejected)
    assert fault.code == "unauthorized_client"
