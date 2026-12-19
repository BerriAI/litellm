"""Tests for litellm/scripts/check_openapi_docs.py, the scan behind litellm/scripts/openapi_docs_gate.py."""

from collections.abc import Mapping
from typing import Final

import pytest

import check_openapi_docs as checker

_BODY: Final = {"content": {"application/json": {"schema": {"type": "object"}}}}
_RESPONSES: Final = {"200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Out"}}}}}
_DOCUMENTED: Final = {"description": "Does a thing", "requestBody": _BODY, "responses": _RESPONSES}


def _post_with_media_types(request_media_type: str, response_media_type: str) -> Mapping[str, object]:
    return {
        **_DOCUMENTED,
        "requestBody": {"content": {request_media_type: {"schema": {"type": "string"}}}},
        "responses": {"200": {"content": {response_media_type: {"schema": {"type": "string"}}}}},
    }


@pytest.mark.parametrize("request_type, response_type", [
    ("application/json", "application/json"), ("application/sdp", "application/sdp"),
    ("multipart/form-data", "application/json"),
    ("application/connect+proto", "text/event-stream"), ("application/proto", "application/proto"),
])
def test_a_fully_documented_post_has_no_findings(request_type: str, response_type: str) -> None:
    operation: Final = _post_with_media_types(request_type, response_type)
    assert checker.violations({"paths": {"/v1/thing": {"post": operation}}}) == ()


def test_a_documented_created_response_satisfies_the_success_schema_rule() -> None:
    operation: Final = {**_DOCUMENTED, "responses": {"201": _RESPONSES["200"]}}
    assert checker.violations({"paths": {"/v1/thing": {"post": operation}}}) == ()


def test_reusable_request_and_created_response_components_supply_schemas() -> None:
    spec: Final = {
        "paths": {"/v1/thing": {"post": {
            "description": "Creates a thing",
            "requestBody": {"$ref": "#/components/requestBodies/CreateAlias"},
            "responses": {"201": {"$ref": "#/components/responses/Created"}},
        }}},
        "components": {
            "requestBodies": {"CreateAlias": {"$ref": "#/components/requestBodies/Create"}, "Create": _BODY},
            "responses": {"Created": _RESPONSES["200"]},
        },
    }
    assert checker.violations(spec) == ()


@pytest.mark.parametrize("ref", (
    "#/components/requestBodies/Missing",
    "#/components/requestBodies/Loop",
    "#/components/responses/Created",
    "other.yaml#/components/requestBodies/Create",
))
def test_unusable_request_body_references_still_report_missing_schema(ref: str) -> None:
    operation: Final = {**_DOCUMENTED, "requestBody": {"$ref": ref}}
    spec: Final = {
        "paths": {"/v1/thing": {"post": operation}},
        "components": {
            "requestBodies": {"Loop": {"$ref": "#/components/requestBodies/Loop"}},
            "responses": {"Created": _RESPONSES["200"]},
        },
    }
    assert checker.violations(spec) == (checker.Violation("POST", "/v1/thing", "OA001"),)


@pytest.mark.parametrize("responses", (
    {},
    {"201": {"description": "Created"}},
    {"201": {"content": {"application/json": {"schema": {}}}}},
    {"422": _RESPONSES["200"]},
))
def test_an_error_schema_or_an_untyped_created_response_cannot_replace_a_success_schema(
    responses: Mapping[str, object],
) -> None:
    operation: Final = {**_DOCUMENTED, "responses": responses}
    assert checker.violations({"paths": {"/v1/thing": {"post": operation}}}) == (
        checker.Violation("POST", "/v1/thing", "OA003"),
    )


def test_a_schema_under_another_media_type_still_counts_as_undocumented() -> None:
    operation: Final = _post_with_media_types("application/octet-stream", "audio/wav")
    assert {v.code for v in checker.violations({"paths": {"/v1/thing": {"post": operation}}})} == {"OA001", "OA003"}


def test_each_missing_piece_is_its_own_rule() -> None:
    bare: Final = {"summary": "Thing", "responses": {"200": {"description": "Successful Response"}}}
    codes: Final = {v.code for v in checker.violations({"paths": {"/v1/thing": {"post": bare}}})}
    assert codes == {"OA001", "OA002", "OA003"}


@pytest.mark.parametrize("body", [{}, {"content": {"multipart/form-data": {}}}, {"content": {"application/proto": {}}}])
def test_only_the_missing_piece_is_reported(body: Mapping[str, object]) -> None:
    no_body: Final = {**_DOCUMENTED, "requestBody": body}
    blank_description: Final = {**_DOCUMENTED, "description": "   "}
    untyped_200: Final = {**_DOCUMENTED, "responses": {"200": {"content": {"application/json": {"schema": {}}}}}}
    spec: Final = {
        "paths": {
            "/a": {"post": no_body},
            "/b": {"post": blank_description},
            "/c": {"post": untyped_200},
        }
    }
    assert checker.violations(spec) == (
        checker.Violation("POST", "/a", "OA001"),
        checker.Violation("POST", "/b", "OA002"),
        checker.Violation("POST", "/c", "OA003"),
    )


def test_non_post_operations_are_not_gated() -> None:
    spec: Final = {"paths": {"/v1/thing": {"get": {}, "delete": {}, "put": {}, "post": _DOCUMENTED}}}
    assert checker.violations(spec) == ()


def test_findings_are_sorted_by_path_so_counts_are_stable() -> None:
    spec: Final = {"paths": {"/z": {"post": {}}, "/a": {"post": {}}}}
    assert [v.path for v in checker.violations(spec)] == ["/a", "/a", "/a", "/z", "/z", "/z"]


def test_main_reads_a_spec_file_and_prints_one_line_per_finding(tmp_path, capsys) -> None:
    spec_file: Final = tmp_path / "openapi.json"
    spec_file.write_text('{"paths": {"/v1/thing": {"post": {"description": "x", "requestBody": {}}}}}')
    assert checker.main([str(spec_file)]) == 0
    assert capsys.readouterr().out.splitlines() == ["POST /v1/thing OA001", "POST /v1/thing OA003"]
