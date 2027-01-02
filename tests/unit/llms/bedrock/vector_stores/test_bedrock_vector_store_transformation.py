import asyncio
import json
import traceback
from uuid import uuid4
from collections.abc import Mapping
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import botocore.session
import httpx2 as httpx
import openai
import pytest
import respx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.vector_stores import transformation as bedrock_vector_store_transformation
from litellm.llms.bedrock.vector_stores.transformation import BedrockVectorStoreConfig
from litellm.llms.custom_httpx import llm_http_handler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.vector_stores import VectorStoreSearchResponse


def test_transform_search_request():
    """
    Test that BedrockVectorStoreConfig correctly transforms search vector store requests.

    Verifies that the transformation creates the proper URL endpoint and request body
    with the expected retrievalQuery structure.
    """
    config = BedrockVectorStoreConfig()
    mock_log = MagicMock()
    mock_log.model_call_details = {}

    url, body = config.transform_search_vector_store_request(
        vector_store_id="kb123",
        query="hello",
        vector_store_search_optional_params={},
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params={},
        extra_body=None,
    )

    assert url.endswith("/kb123/retrieve")
    assert body["retrievalQuery"].get("text") == "hello"


def test_transform_search_request_encodes_vector_store_id():
    config = BedrockVectorStoreConfig()
    mock_log = MagicMock()
    mock_log.model_call_details = {}

    url, body = config.transform_search_vector_store_request(
        vector_store_id="../../knowledgebases/other?x=1#frag",
        query="hello",
        vector_store_search_optional_params={},
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params={},
        extra_body=None,
    )

    assert (
        url == "https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases/..%2F..%2Fknowledgebases%2Fother"
        "%3Fx%3D1%23frag/retrieve"
    )
    assert body["retrievalQuery"].get("text") == "hello"


def test_transform_search_request_uses_only_retrieval_config_from_extra_body():
    config = BedrockVectorStoreConfig()
    mock_log = MagicMock()
    mock_log.model_call_details = {}

    url, body = config.transform_search_vector_store_request(
        vector_store_id="kb123",
        query="hello",
        vector_store_search_optional_params={},
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params={},
        extra_body={
            "retrievalConfiguration": {
                "vectorSearchConfiguration": {
                    "overrideSearchType": "HYBRID",
                    "numberOfResults": 8,
                }
            },
            "unrelatedField": {"should_not": "be_forwarded"},
        },
    )

    assert url.endswith("/kb123/retrieve")
    assert body["retrievalQuery"].get("text") == "hello"
    assert body["retrievalConfiguration"]["vectorSearchConfiguration"]["overrideSearchType"] == "HYBRID"
    assert "unrelatedField" not in body
    assert "userContext" not in body


def test_transform_search_request_does_not_mutate_extra_body_and_overrides_number_of_results():
    config = BedrockVectorStoreConfig()
    mock_log = MagicMock()
    mock_log.model_call_details = {}
    extra_body = {
        "retrievalConfiguration": {
            "vectorSearchConfiguration": {
                "overrideSearchType": "HYBRID",
                "numberOfResults": 8,
            }
        }
    }

    _, body = config.transform_search_vector_store_request(
        vector_store_id="kb123",
        query="hello",
        vector_store_search_optional_params={"max_num_results": 10},
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params={},
        extra_body=extra_body,
    )

    assert body["retrievalConfiguration"]["vectorSearchConfiguration"]["numberOfResults"] == 10
    assert extra_body["retrievalConfiguration"]["vectorSearchConfiguration"]["numberOfResults"] == 8


def test_transform_search_request_overrides_filter_without_mutating_extra_body():
    config = BedrockVectorStoreConfig()
    mock_log = MagicMock()
    mock_log.model_call_details = {}
    extra_body = {
        "retrievalConfiguration": {"vectorSearchConfiguration": {"filter": {"equals": {"key": "tenant", "value": "a"}}}}
    }
    new_filter = {"equals": {"key": "tenant", "value": "b"}}

    _, body = config.transform_search_vector_store_request(
        vector_store_id="kb123",
        query="hello",
        vector_store_search_optional_params={"filters": new_filter},
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params={},
        extra_body=extra_body,
    )

    assert body["retrievalConfiguration"]["vectorSearchConfiguration"]["filter"] == new_filter
    assert extra_body["retrievalConfiguration"]["vectorSearchConfiguration"]["filter"]["equals"]["value"] == "a"


def _search_body(extra_body: dict[str, object] | None, litellm_params: dict[str, object]) -> dict[str, object]:
    config: Final = BedrockVectorStoreConfig()
    mock_log: Final = MagicMock()
    mock_log.model_call_details = {}
    _, body = config.transform_search_vector_store_request(
        vector_store_id="kb123",
        query="hello",
        vector_store_search_optional_params={"max_num_results": 3},
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params=litellm_params,
        extra_body=extra_body,
    )
    return body


def test_transform_search_request_forwards_user_context_from_extra_body():
    body = _search_body(extra_body={"userContext": {"userId": "alice@example.com"}}, litellm_params={})

    assert body["userContext"] == {"userId": "alice@example.com"}
    assert body["retrievalConfiguration"] == {"vectorSearchConfiguration": {"numberOfResults": 3}}


def test_transform_search_request_forwards_top_level_user_context_from_litellm_params():
    body = _search_body(
        extra_body=None,
        litellm_params={"vector_store_id": "kb123", "user_context": {"userId": "bob@example.com"}},
    )

    assert body["userContext"] == {"userId": "bob@example.com"}


def test_transform_search_request_prefers_extra_body_user_context_over_top_level():
    body = _search_body(
        extra_body={"userContext": {"userId": "alice@example.com"}},
        litellm_params={"userContext": {"userId": "bob@example.com"}},
    )

    assert body["userContext"] == {"userId": "alice@example.com"}


S3_VECTORS_METADATA: Final = {
    "x-amz-bedrock-kb-chunk-id": "764f684b-5a68-4950-9881-50250f22e87d",
    "x-amz-bedrock-kb-data-source-id": "CYQOANZ7OJ",
}


@pytest.mark.parametrize(
    ("location", "metadata", "expected_filename", "expected_file_id"),
    [
        (
            {"type": "S3", "s3Location": {"uri": "s3://kb-docs/hr/hr-2024.txt"}},
            S3_VECTORS_METADATA,
            "hr-2024.txt",
            "s3://kb-docs/hr/hr-2024.txt",
        ),
        (
            {"type": "WEB", "webLocation": {"url": "https://docs.litellm.ai/tutorial/setup.html"}},
            S3_VECTORS_METADATA,
            "setup.html",
            "https://docs.litellm.ai/tutorial/setup.html",
        ),
        (
            {"type": "CONFLUENCE", "confluenceLocation": {"url": "https://wiki.example.com/display/ENG/Runbook"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "SALESFORCE", "salesforceLocation": {"url": "https://example.my.salesforce.com/0015g00000Abc"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {
                "type": "SHAREPOINT",
                "sharePointLocation": {"url": "https://example.sharepoint.com/sites/hr/policy.docx"},
            },
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "GOOGLEDRIVE", "googleDriveLocation": {"url": "https://drive.google.com/file/d/1AbC/view"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "ONEDRIVE", "oneDriveLocation": {"url": "https://onedrive.live.com/docs/plan.pdf"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "KENDRA", "kendraDocumentLocation": {"uri": "https://kendra.example.com/faq.html"}},
            S3_VECTORS_METADATA,
            "faq.html",
            "https://kendra.example.com/faq.html",
        ),
        (
            {"type": "CUSTOM", "customDocumentLocation": {"id": "manual:folder/doc-42"}},
            S3_VECTORS_METADATA,
            "manual:folder/doc-42",
            "manual:folder/doc-42",
        ),
        (
            {"type": "S3", "s3Location": {"uri": "s3://kb-docs/reports/Q1#draft?.txt"}},
            S3_VECTORS_METADATA,
            "Q1#draft?.txt",
            "s3://kb-docs/reports/Q1#draft?.txt",
        ),
        (
            {"type": "S3", "s3Location": {"uri": "s3://kb-docs/?summary.txt"}},
            S3_VECTORS_METADATA,
            "?summary.txt",
            "s3://kb-docs/?summary.txt",
        ),
        (
            {"type": "WEB", "webLocation": {"url": "https://blog.example.com/?p=123"}},
            S3_VECTORS_METADATA,
            "blog.example.com",
            "https://blog.example.com/?p=123",
        ),
        (
            {"type": "WEB", "webLocation": {"url": "https://docs.example.com/guide/setup/"}},
            S3_VECTORS_METADATA,
            "setup",
            "https://docs.example.com/guide/setup/",
        ),
        ({"type": "S3", "s3Location": {"uri": "s3://kb-docs/"}}, S3_VECTORS_METADATA, "kb-docs", "s3://kb-docs/"),
        (
            {"type": "S3", "s3Location": {"uri": "s3://kb-docs/reports/"}},
            S3_VECTORS_METADATA,
            "reports",
            "s3://kb-docs/reports/",
        ),
        (
            {"type": "S3", "s3Location": {"uri": "s3:///"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "WEB", "webLocation": {"url": "https://docs.example.com/"}},
            S3_VECTORS_METADATA,
            "docs.example.com",
            "https://docs.example.com/",
        ),
        (
            {"type": "WEB", "webLocation": {"url": "http://[::1/broken"}},
            S3_VECTORS_METADATA,
            "http://[::1/broken",
            "http://[::1/broken",
        ),
        (
            {"type": "KENDRA", "kendraDocumentLocation": {"uri": "/"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "SQL", "sqlLocation": {"query": "SELECT * FROM policies"}},
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (
            {"type": "S3", "s3Location": {"uri": "s3://kb-docs/hr/hr-2024.txt"}},
            {**S3_VECTORS_METADATA, "x-amz-bedrock-kb-source-uri": "https://www.litellm.ai"},
            "www.litellm.ai",
            "https://www.litellm.ai",
        ),
        (
            None,
            {**S3_VECTORS_METADATA, "x-amz-bedrock-kb-source-uri": "s3://kb-docs/reports/Q1#draft?.txt"},
            "Q1",
            "s3://kb-docs/reports/Q1#draft?.txt",
        ),
        (
            None,
            {**S3_VECTORS_METADATA, "x-amz-bedrock-kb-source-uri": "https://docs.example.com/guide/setup/"},
            "docs.example.com",
            "https://docs.example.com/guide/setup/",
        ),
        (None, {**S3_VECTORS_METADATA, "x-amz-bedrock-kb-source-uri": "s3://kb-docs"}, "kb-docs", "s3://kb-docs"),
        (
            None,
            {"x-amz-bedrock-kb-source-uri": "http://[::1/broken"},
            "http://[::1/broken",
            "http://[::1/broken",
        ),
        (
            None,
            S3_VECTORS_METADATA,
            "bedrock-kb-document-CYQOANZ7OJ",
            "bedrock-kb-764f684b-5a68-4950-9881-50250f22e87d",
        ),
        (None, {}, "bedrock-kb-document-unknown", "bedrock-kb-unknown"),
    ],
)
def test_search_hit_names_its_source_document_from_metadata_or_location(
    location: dict[str, object] | None,
    metadata: dict[str, str],
    expected_filename: str,
    expected_file_id: str,
):
    retrieval_result: Final = {"content": {"text": "chunk"}, "metadata": metadata, "score": 0.7}
    body: Final = {
        "retrievalResults": [retrieval_result if location is None else {**retrieval_result, "location": location}]
    }
    logging_obj: Final = MagicMock(model_call_details={"query": "vacation policy"})

    response: Final = BedrockVectorStoreConfig().transform_search_vector_store_response(
        httpx.Response(200, json=body), logging_obj
    )

    assert [(hit["filename"], hit["file_id"]) for hit in response["data"]] == [(expected_filename, expected_file_id)]
    assert response["data"][0]["attributes"] == metadata


def test_get_attributes_from_metadata():
    """Test that attributes are correctly extracted from metadata."""
    config = BedrockVectorStoreConfig()

    metadata = {
        "x-amz-bedrock-kb-source-uri": "https://www.litellm.ai",
        "x-amz-bedrock-kb-chunk-id": "1%3A0%3AjNYPg5YByRuP5PdK96co",
        "x-amz-bedrock-kb-data-source-id": "CCEJIRXXFI",
    }
    attributes = config._get_attributes_from_metadata(metadata)
    assert attributes == metadata
    assert attributes is not metadata

    attributes = config._get_attributes_from_metadata({})
    assert attributes == {}

    attributes = config._get_attributes_from_metadata(None)
    assert attributes == {}


BEDROCK_RETRIEVE_URL = "https://bedrock-agent-runtime.us-east-1.amazonaws.com/knowledgebases/T37J8R4WTM/retrieve"
BEDROCK_RETRIEVE_RESPONSE = {
    "retrievalResults": [
        {
            "content": {"text": "Mock search result"},
            "location": {"type": "S3", "s3Location": {"uri": "s3://docs/setup.html"}},
            "metadata": {
                "x-amz-bedrock-kb-source-uri": "https://docs.litellm.ai/setup.html",
                "x-amz-bedrock-kb-chunk-id": "chunk-1",
            },
            "score": 0.9,
        }
    ]
}


@pytest.mark.asyncio
async def test_bedrock_search_with_router(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch):
    import litellm
    from litellm.router import Router

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    retrieve_route = respx_mock.post(BEDROCK_RETRIEVE_URL).mock(
        return_value=httpx.Response(200, json=BEDROCK_RETRIEVE_RESPONSE)
    )

    _router = Router(model_list=[])
    search_response = await _router.avector_store_search(
        query="what happens after we add a model",
        vector_store_id="T37J8R4WTM",
        custom_llm_provider="bedrock",
        aws_access_key_id="test_access_key",
        aws_secret_access_key="test_secret_key",
        aws_region_name="us-east-1",
    )

    assert retrieve_route.call_count == 1
    request = retrieve_route.calls.last.request
    assert "AWS4-HMAC-SHA256 Credential=test_access_key" in request.headers["authorization"]
    body = json.loads(request.read())
    assert body["retrievalQuery"]["text"] == "what happens after we add a model"

    assert search_response is not None
    assert search_response["object"] == "vector_store.search_results.page"
    assert len(search_response["data"]) == 1
    assert search_response["data"][0]["score"] == 0.9
    assert search_response["data"][0]["content"][0]["text"] == "Mock search result"


@pytest.mark.asyncio
async def test_bedrock_search_with_credentials_managed_registry(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    """
    Test that the vector store search uses the credential accessor from the registry
    when AWS environment variables are not set, ensuring credentials are managed properly.
    """
    from datetime import datetime, timezone

    import litellm
    from litellm.router import Router
    from litellm.types.utils import CredentialItem
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    test_credentials = CredentialItem(
        credential_name="bedrock-litellm-website-knowledgebase",
        credential_info={
            "provider": "aws",
            "description": "Test AWS credentials for bedrock",
        },
        credential_values={
            "aws_access_key_id": "test_access_key",
            "aws_secret_access_key": "test_secret_key",
            "aws_region_name": "us-east-1",
        },
    )

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "credential_list", [test_credentials])
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)

    vector_store = LiteLLM_ManagedVectorStore(
        vector_store_id="T37J8R4WTM",
        custom_llm_provider="bedrock",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        litellm_credential_name="bedrock-litellm-website-knowledgebase",
    )

    registry = VectorStoreRegistry([vector_store])
    monkeypatch.setattr(litellm, "vector_store_registry", registry)

    retrieve_route = respx_mock.post(BEDROCK_RETRIEVE_URL).mock(
        return_value=httpx.Response(200, json=BEDROCK_RETRIEVE_RESPONSE)
    )

    _router = Router(model_list=[])
    search_response = await _router.avector_store_search(
        query="what happens after we add a model",
        vector_store_id="T37J8R4WTM",
        custom_llm_provider="bedrock",
    )

    assert retrieve_route.call_count == 1
    request = retrieve_route.calls.last.request
    assert "AWS4-HMAC-SHA256 Credential=test_access_key" in request.headers["authorization"]

    assert search_response["data"][0]["score"] == 0.9
    assert search_response["data"][0]["content"][0]["text"] == "Mock search result"


async def _search_with_filters(respx_mock: respx.MockRouter, filters: object, **kwargs: object) -> respx.Route:
    import litellm

    retrieve_route: Final = respx_mock.post(BEDROCK_RETRIEVE_URL).mock(
        return_value=httpx.Response(200, json=BEDROCK_RETRIEVE_RESPONSE)
    )
    await litellm.vector_stores.asearch(
        vector_store_id="T37J8R4WTM",
        query="vacation policy",
        filters=filters,
        custom_llm_provider="bedrock",
        aws_access_key_id="test_access_key",
        aws_secret_access_key="test_secret_key",
        aws_region_name="us-east-1",
        **kwargs,
    )
    return retrieve_route


def _sent_filter(retrieve_route: respx.Route) -> object:
    body: Final = json.loads(retrieve_route.calls.last.request.read())
    return body.get("retrievalConfiguration", {}).get("vectorSearchConfiguration", {}).get("filter")


@pytest.mark.parametrize(
    ("openai_filter", "aws_filter"),
    [
        pytest.param(
            {"type": "eq", "key": "department", "value": "hr"},
            {"equals": {"key": "department", "value": "hr"}},
            id="eq",
        ),
        pytest.param(
            {"type": "ne", "key": "archived", "value": True},
            {"notEquals": {"key": "archived", "value": True}},
            id="ne-bool",
        ),
        pytest.param(
            {"type": "gt", "key": "year", "value": 2022},
            {"greaterThan": {"key": "year", "value": 2022}},
            id="gt-int",
        ),
        pytest.param(
            {"type": "gte", "key": "score", "value": 0.5},
            {"greaterThanOrEquals": {"key": "score", "value": 0.5}},
            id="gte-float",
        ),
        pytest.param(
            {"type": "lt", "key": "year", "value": 2024},
            {"lessThan": {"key": "year", "value": 2024}},
            id="lt",
        ),
        pytest.param(
            {"type": "lte", "key": "year", "value": 2024},
            {"lessThanOrEquals": {"key": "year", "value": 2024}},
            id="lte",
        ),
        pytest.param(
            {"type": "in", "key": "department", "value": ["hr", "sales"]},
            {"in": {"key": "department", "value": ["hr", "sales"]}},
            id="in",
        ),
        pytest.param(
            {"type": "nin", "key": "department", "value": ["hr", "sales"]},
            {"notIn": {"key": "department", "value": ["hr", "sales"]}},
            id="nin",
        ),
        pytest.param(
            {"type": "in", "key": "year", "value": [2023, 2024]},
            {"orAll": [{"equals": {"key": "year", "value": 2023}}, {"equals": {"key": "year", "value": 2024}}]},
            id="in-numbers-as-or-of-equals",
        ),
        pytest.param(
            {"type": "nin", "key": "year", "value": [2022, 2023]},
            {"andAll": [{"notEquals": {"key": "year", "value": 2022}}, {"notEquals": {"key": "year", "value": 2023}}]},
            id="nin-numbers-as-and-of-not-equals",
        ),
        pytest.param(
            {"type": "in", "key": "code", "value": ["hr", 7]},
            {"orAll": [{"equals": {"key": "code", "value": "hr"}}, {"equals": {"key": "code", "value": 7}}]},
            id="in-strings-and-numbers-as-or-of-equals",
        ),
        pytest.param(
            {"type": "in", "key": "year", "value": [2023]},
            {"equals": {"key": "year", "value": 2023}},
            id="in-one-number-unwrapped",
        ),
        pytest.param(
            {
                "type": "and",
                "filters": [
                    {"type": "eq", "key": "department", "value": "hr"},
                    {"type": "gte", "key": "year", "value": 2024},
                ],
            },
            {
                "andAll": [
                    {"equals": {"key": "department", "value": "hr"}},
                    {"greaterThanOrEquals": {"key": "year", "value": 2024}},
                ]
            },
            id="and",
        ),
        pytest.param(
            {
                "type": "or",
                "filters": [
                    {"type": "eq", "key": "department", "value": "sales"},
                    {
                        "type": "and",
                        "filters": [
                            {"type": "eq", "key": "department", "value": "hr"},
                            {"type": "lt", "key": "year", "value": 2024},
                        ],
                    },
                ],
            },
            {
                "orAll": [
                    {"equals": {"key": "department", "value": "sales"}},
                    {
                        "andAll": [
                            {"equals": {"key": "department", "value": "hr"}},
                            {"lessThan": {"key": "year", "value": 2024}},
                        ]
                    },
                ]
            },
            id="or-with-nested-and",
        ),
        pytest.param(
            {"type": "or", "filters": [{"type": "eq", "key": "department", "value": "hr"}]},
            {"equals": {"key": "department", "value": "hr"}},
            id="one-member-compound-unwrapped",
        ),
        pytest.param(
            {
                "type": "and",
                "filters": [
                    {"type": "eq", "key": "department", "value": "hr"},
                    {
                        "type": "and",
                        "filters": [
                            {"type": "gte", "key": "year", "value": 2023},
                            {"type": "lt", "key": "year", "value": 2025},
                        ],
                    },
                ],
            },
            {
                "andAll": [
                    {"equals": {"key": "department", "value": "hr"}},
                    {"greaterThanOrEquals": {"key": "year", "value": 2023}},
                    {"lessThan": {"key": "year", "value": 2025}},
                ]
            },
            id="and-inside-and-joins-the-group",
        ),
        pytest.param(
            {
                "type": "and",
                "filters": [
                    {"type": "eq", "key": "department", "value": "hr"},
                    {"type": "nin", "key": "year", "value": [2022, 2023]},
                ],
            },
            {
                "andAll": [
                    {"equals": {"key": "department", "value": "hr"}},
                    {"notEquals": {"key": "year", "value": 2022}},
                    {"notEquals": {"key": "year", "value": 2023}},
                ]
            },
            id="nin-numbers-inside-and-joins-the-group",
        ),
        pytest.param(
            {
                "type": "and",
                "filters": [
                    {"type": "eq", "key": "department", "value": "hr"},
                    {
                        "type": "or",
                        "filters": [
                            {"type": "in", "key": "year", "value": [2023, 2024]},
                            {"type": "eq", "key": "department", "value": "sales"},
                        ],
                    },
                ],
            },
            {
                "andAll": [
                    {"equals": {"key": "department", "value": "hr"}},
                    {
                        "orAll": [
                            {"equals": {"key": "year", "value": 2023}},
                            {"equals": {"key": "year", "value": 2024}},
                            {"equals": {"key": "department", "value": "sales"}},
                        ]
                    },
                ]
            },
            id="in-numbers-inside-or-joins-the-group",
        ),
        pytest.param(
            {"andAll": [{"equals": {"key": "a", "value": 1}}, {"startsWith": {"key": "b", "value": "x"}}]},
            {"andAll": [{"equals": {"key": "a", "value": 1}}, {"startsWith": {"key": "b", "value": "x"}}]},
            id="aws-native-unchanged",
        ),
        pytest.param(
            {"key": "department", "value": "hr", "operator": "ne"},
            {"notEquals": {"key": "department", "value": "hr"}},
            id="operator-shape-still-mapped",
        ),
        pytest.param(
            {"key": "department", "value": "hr", "operator": "eq", "type": "string"},
            {"equals": {"key": "department", "value": "hr"}},
            id="operator-shape-with-type-key-still-mapped",
        ),
        pytest.param(
            {
                "and": [
                    {"key": "department", "value": "hr", "operator": "eq"},
                    {"key": "year", "value": 2024, "operator": "gte"},
                ]
            },
            {
                "andAll": [
                    {"equals": {"key": "department", "value": "hr"}},
                    {"greaterThanOrEquals": {"key": "year", "value": 2024}},
                ]
            },
            id="and-list-shape-still-mapped",
        ),
        pytest.param(
            {
                "type": "and",
                "and": [
                    {"key": "department", "value": "hr", "operator": "eq"},
                    {"key": "year", "value": 2024, "operator": "gte"},
                ],
            },
            {
                "andAll": [
                    {"equals": {"key": "department", "value": "hr"}},
                    {"greaterThanOrEquals": {"key": "year", "value": 2024}},
                ]
            },
            id="and-list-shape-with-type-key-still-mapped",
        ),
    ],
)
@pytest.mark.asyncio
async def test_search_sends_openai_filters_as_aws_retrieval_filters(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    openai_filter: dict[str, object],
    aws_filter: dict[str, object],
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    retrieve_route: Final = await _search_with_filters(respx_mock, openai_filter)

    assert _sent_filter(retrieve_route) == aws_filter


AWS_RETRIEVAL_FILTER_KEYS: Final = tuple(
    botocore.session.get_session().get_service_model("bedrock-agent-runtime").shape_for("RetrievalFilter").members
)


@pytest.mark.parametrize("aws_key", AWS_RETRIEVAL_FILTER_KEYS)
@pytest.mark.asyncio
async def test_search_sends_aws_native_filters_with_a_type_key_unchanged(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, aws_key: str
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    aws_filter: Final = {aws_key: {"key": "department", "value": "hr"}, "type": "eq"}

    retrieve_route: Final = await _search_with_filters(respx_mock, aws_filter)

    assert _sent_filter(retrieve_route) == aws_filter


INVALID_FILTERS: Final = (
    ("unknown-type", {"type": "regex", "key": "department", "value": "h.*"}, "'regex'"),
    ("missing-value", {"type": "eq", "key": "department"}, "filters.eq.value"),
    ("empty-compound", {"type": "and", "filters": []}, "filters.and.filters:"),
    (
        "untyped-member",
        {"type": "and", "filters": [{"type": "eq", "key": "department", "value": "hr"}, {"key": "year"}]},
        "filters.and.filters.1",
    ),
    ("bools-in-list", {"type": "in", "key": "remote", "value": [True, False]}, "filters.in.value"),
    ("not-an-object", [{"type": "eq", "key": "department", "value": "hr"}], "filters must be an object, got list"),
    ("empty-object", {}, "filters must not be empty"),
    (
        "extra-key-on-comparison",
        {"type": "eq", "key": "department", "value": "hr", "filters": [{"type": "eq", "key": "year", "value": 2024}]},
        "filters.eq.filters: Extra inputs are not permitted",
    ),
    (
        "extra-key-on-compound",
        {"type": "or", "filters": [{"type": "eq", "key": "department", "value": "hr"}], "key": "year"},
        "filters.or.key: Extra inputs are not permitted",
    ),
    ("in-scalar", {"type": "in", "key": "department", "value": "hr"}, "filters.in.value"),
    ("in-empty-list", {"type": "in", "key": "department", "value": []}, "filters.in.value: Value error, must not be"),
    ("eq-list", {"type": "eq", "key": "department", "value": ["hr"]}, "filters.eq.value"),
    ("gt-string", {"type": "gt", "key": "year", "value": "2023"}, "filters.gt.value"),
    ("gte-bool", {"type": "gte", "key": "year", "value": True}, "filters.gte.value"),
)


@pytest.mark.parametrize(
    ("filters", "reason"), [pytest.param(filters, reason, id=case) for case, filters, reason in INVALID_FILTERS]
)
@pytest.mark.asyncio
async def test_search_rejects_invalid_filters_with_400_without_calling_aws(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, filters: object, reason: str
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    retrieve_route: Final = respx_mock.post(BEDROCK_RETRIEVE_URL).mock(
        return_value=httpx.Response(200, json=BEDROCK_RETRIEVE_RESPONSE)
    )

    with pytest.raises(litellm.BadRequestError) as error:
        await litellm.vector_stores.asearch(
            vector_store_id="T37J8R4WTM",
            query="vacation policy",
            filters=filters,
            custom_llm_provider="bedrock",
            aws_access_key_id="test_access_key",
            aws_secret_access_key="test_secret_key",
            aws_region_name="us-east-1",
        )

    assert error.value.status_code == 400
    assert reason in error.value.message
    assert retrieve_route.call_count == 0


@pytest.mark.parametrize("filters", [pytest.param(filters, id=case) for case, filters, _ in INVALID_FILTERS])
@pytest.mark.parametrize("drop_params_source", ["request", "global"])
@pytest.mark.asyncio
async def test_search_drops_invalid_filters_under_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, filters: object, drop_params_source: str
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", drop_params_source == "global")
    request_kwargs: Final = {"drop_params": True} if drop_params_source == "request" else {}

    retrieve_route: Final = await _search_with_filters(respx_mock, filters, **request_kwargs)

    assert retrieve_route.call_count == 1
    assert _sent_filter(retrieve_route) is None


async def _rejection(respx_mock: respx.MockRouter, filters: object) -> BaseException:
    import litellm

    with pytest.raises(litellm.BadRequestError) as error:
        await _search_with_filters(respx_mock, filters)
    return error.value


def _nested_compound(depth: int) -> Mapping[str, object]:
    if depth == 0:
        return {"type": "eq", "key": "year"}
    return {"type": "and", "filters": [_nested_compound(depth - 1)]}


@pytest.mark.parametrize(
    ("one_bad_item", "many_bad_items"),
    [
        pytest.param(
            {"type": "in", "key": "remote", "value": [True]},
            {"type": "in", "key": "remote", "value": [True] * 1000},
            id="bools-in-list",
        ),
        pytest.param(
            {"type": "and", "filters": [{"key": "year"}]},
            {"type": "and", "filters": [{"key": "year"}] * 1000},
            id="untyped-members",
        ),
    ],
)
@pytest.mark.asyncio
async def test_search_rejection_names_the_first_bad_item_however_many_follow(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    one_bad_item: dict[str, object],
    many_bad_items: dict[str, object],
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)

    assert str(await _rejection(respx_mock, many_bad_items)) == str(await _rejection(respx_mock, one_bad_item))


@pytest.mark.asyncio
async def test_search_rejection_and_its_traceback_do_not_grow_with_nesting_depth(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)

    shallow: Final = await _rejection(respx_mock, _nested_compound(160))
    deep: Final = await _rejection(respx_mock, _nested_compound(240))

    assert len(str(deep)) == len(str(shallow))
    assert "eq.value" in str(deep)
    assert len("".join(traceback.format_exception(deep))) == len("".join(traceback.format_exception(shallow)))


@pytest.mark.asyncio
async def test_search_rejection_names_a_bad_member_the_same_wherever_it_sits(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    good: Final = {"type": "eq", "key": "department", "value": "hr"}
    bad: Final = {"key": "year"}

    bad_first: Final = str(await _rejection(respx_mock, {"type": "and", "filters": [bad, good]}))
    bad_last: Final = str(await _rejection(respx_mock, {"type": "and", "filters": [good, bad]}))

    assert bad_first.replace("filters.and.filters.0", "filters.and.filters.1") == bad_last
    assert "..." not in bad_last


async def _search_knowledge_base(
    asynchronous: bool, respond: MagicMock, extra_headers: Mapping[str, object]
) -> VectorStoreSearchResponse:
    request_kwargs: Final = {
        "vector_store_id": "T37J8R4WTM",
        "query": "what happens after we add a model",
        "custom_llm_provider": "bedrock",
        "aws_access_key_id": "test_access_key",
        "aws_secret_access_key": "test_secret_key",
        "aws_region_name": "us-east-1",
        "extra_headers": extra_headers,
    }
    if asynchronous:
        return await litellm.vector_stores.asearch(
            **request_kwargs, client=AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        )
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        return litellm.vector_stores.search(**request_kwargs, client=HTTPHandler(client=transport))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_null_extra_header_still_searches_the_knowledge_base(asynchronous: bool) -> None:
    respond: Final = MagicMock(return_value=httpx.Response(200, json=BEDROCK_RETRIEVE_RESPONSE))

    response: Final = await _search_knowledge_base(
        asynchronous, respond, {"x-trace-id": None, "x-gateway-key": "gateway-secret"}
    )

    assert response["data"][0]["content"][0]["text"] == "Mock search result"
    (call,) = respond.call_args_list
    request: Final = call.args[0]
    assert str(request.url) == BEDROCK_RETRIEVE_URL
    assert "AWS4-HMAC-SHA256 Credential=test_access_key" in request.headers["authorization"]
    assert request.headers["x-gateway-key"] == "gateway-secret"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_non_string_extra_header_error_does_not_echo_its_value(asynchronous: bool) -> None:
    respond: Final = MagicMock(return_value=httpx.Response(200, json=BEDROCK_RETRIEVE_RESPONSE))

    with pytest.raises(openai.APIError) as error:
        await _search_knowledge_base(asynchronous, respond, {"x-tenant-pin": 918273645})

    assert "918273645" not in str(error.value)
    respond.assert_not_called()


def _image_search_body(media_type: str, extra_body: dict[str, object] | None) -> dict[str, object]:
    config: Final = BedrockVectorStoreConfig()
    mock_log: Final = MagicMock()
    mock_log.model_call_details = {}
    _, body = config.transform_search_vector_store_request(
        vector_store_id="kb123",
        query="",
        vector_store_search_optional_params={
            "max_num_results": 3,
            "query_image": {"type": "base64", "media_type": media_type, "data": "aW1hZ2UtYnl0ZXM="},
        },
        api_base="https://bedrock-agent-runtime.us-west-2.amazonaws.com/knowledgebases",
        litellm_logging_obj=mock_log,
        litellm_params={},
        extra_body=extra_body,
    )
    return body


@pytest.mark.parametrize(
    ("media_type", "bedrock_format"),
    [("image/jpeg", "jpeg"), ("image/png", "png"), ("image/gif", "gif"), ("image/webp", "webp")],
)
def test_transform_search_request_sends_query_image_as_an_image_retrieval_query(
    media_type: str, bedrock_format: str
) -> None:
    body: Final = _image_search_body(media_type, extra_body=None)

    assert body["retrievalQuery"] == {
        "type": "IMAGE",
        "image": {"format": bedrock_format, "inlineContent": "aW1hZ2UtYnl0ZXM="},
    }
    assert body["retrievalConfiguration"] == {"vectorSearchConfiguration": {"numberOfResults": 3}}


CALLER_RETRIEVAL_QUERY: Final = {"type": "IMAGE", "image": {"format": "png", "inlineContent": "Y2FsbGVy"}}


@pytest.mark.parametrize("key", ["retrievalQuery", "retrieval_query"])
@pytest.mark.parametrize("source", ["extra_body", "litellm_params"])
def test_transform_search_request_rejects_a_callers_retrieval_query(key: str, source: str) -> None:
    caller_fields: Final = {key: CALLER_RETRIEVAL_QUERY}

    with pytest.raises(litellm.BadRequestError) as exc_info:
        _search_body(
            extra_body=caller_fields if source == "extra_body" else None,
            litellm_params=caller_fields if source == "litellm_params" else {},
        )

    assert exc_info.value.status_code == 400
    assert "query_image" in str(exc_info.value)


def test_transform_search_request_drops_a_callers_retrieval_query_when_drop_params_is_on() -> None:
    body: Final = _search_body(
        extra_body={"retrievalQuery": CALLER_RETRIEVAL_QUERY}, litellm_params={"drop_params": True}
    )

    assert body["retrievalQuery"] == {"text": "hello"}


QUERY_IMAGE: Final = {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQSkZJRg=="}
IMAGE_HIT_METADATA: Final = {
    "x-amz-bedrock-kb-source-uri": "s3://kb-images/shapes/red-circle.jpg",
    "x-amz-bedrock-kb-source-file-mime-type": "image/jpeg",
    "x-amz-bedrock-kb-source-file-modality": "IMAGE",
}
TEXT_HIT_METADATA: Final = {"x-amz-bedrock-kb-source-uri": "s3://kb-docs/shapes.txt"}
MIXED_RETRIEVAL_RESULTS: Final = [
    {
        "content": {"type": "IMAGE", "byteContent": "data:image/png;base64,/9j/4AAQSkZJRg=="},
        "metadata": IMAGE_HIT_METADATA,
        "location": {"type": "S3", "s3Location": {"uri": "s3://kb-images/shapes/red-circle.jpg"}},
        "score": 0.998,
    },
    {"content": {"type": "TEXT", "text": "a red circle"}, "metadata": TEXT_HIT_METADATA, "score": 0.5},
    {"content": {"type": "ROW", "row": []}, "metadata": {}, "score": 0.4},
    {"content": {"type": "AUDIO", "byteContent": "data:audio/mpeg;base64,SUQz"}, "metadata": {}, "score": 0.3},
]
TEXT_HIT: Final = {
    "score": 0.5,
    "content": [{"text": "a red circle", "type": "text"}],
    "file_id": "s3://kb-docs/shapes.txt",
    "filename": "shapes.txt",
    "attributes": TEXT_HIT_METADATA,
}


def _search_response(
    retrieval_results: list[dict[str, object]], query: str = "", query_image: dict[str, str] | None = QUERY_IMAGE
) -> dict[str, object]:
    config: Final = BedrockVectorStoreConfig()
    mock_log: Final = MagicMock()
    mock_log.model_call_details = {"query": query, "query_image": query_image}
    return config.transform_search_vector_store_response(
        response=httpx.Response(200, json={"retrievalResults": retrieval_results}),
        litellm_logging_obj=mock_log,
    )


def test_transform_search_response_to_an_image_search_returns_image_hits_next_to_text_hits() -> None:
    response: Final = _search_response(MIXED_RETRIEVAL_RESULTS)

    assert response["search_query"] == ""
    assert response["data"] == [
        {
            "score": 0.998,
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQSkZJRg=="},
                }
            ],
            "file_id": "s3://kb-images/shapes/red-circle.jpg",
            "filename": "red-circle.jpg",
            "attributes": IMAGE_HIT_METADATA,
        },
        TEXT_HIT,
    ]


def test_transform_search_response_to_a_text_search_returns_only_text_hits() -> None:
    response: Final = _search_response(MIXED_RETRIEVAL_RESULTS, query="red circle", query_image=None)

    assert response["search_query"] == "red circle"
    assert response["data"] == [TEXT_HIT]


@pytest.mark.parametrize(
    ("byte_content", "metadata", "media_type", "data"),
    [
        ("data:image/webp;base64,UklGRg==", {}, "image/webp", "UklGRg=="),
        ("data:image/png;base64,iVBORw0K", {"x-amz-bedrock-kb-source-file-mime-type": ""}, "image/png", "iVBORw0K"),
        (
            "data:image/png;base64,iVBORw0K",
            {"x-amz-bedrock-kb-source-file-mime-type": "application/pdf"},
            "image/png",
            "iVBORw0K",
        ),
        ("/9j/4AAQ", {"x-amz-bedrock-kb-source-file-mime-type": "image/jpeg"}, "image/jpeg", "/9j/4AAQ"),
        ("/9j/4AAQ", {}, "application/octet-stream", "/9j/4AAQ"),
    ],
)
def test_transform_search_response_image_hit_media_type_falls_back_to_the_data_uri(
    byte_content: str, metadata: dict[str, object], media_type: str, data: str
) -> None:
    response: Final = _search_response(
        [{"content": {"type": "IMAGE", "byteContent": byte_content}, "metadata": metadata, "score": 0.9}]
    )

    assert response["data"][0]["content"] == [
        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
    ]


class _SearchLogging:
    def __init__(self, query: str) -> None:
        self.model_call_details: Final = {"query": query}


def test_search_response_keeps_each_text_result_with_its_score_and_metadata() -> None:
    metadata: Final = {"x-amz-bedrock-kb-source-uri": "s3://docs/setup.md", "x-amz-bedrock-kb-chunk-id": "chunk-1"}
    body: Final = {
        "retrievalResults": [
            {"content": {"text": "Run litellm --config config.yaml"}, "metadata": metadata, "score": 0.42},
            {"content": {"type": "IMAGE"}, "score": 0.9},
        ]
    }

    response: Final = BedrockVectorStoreConfig().transform_search_vector_store_response(
        httpx.Response(200, json=body), _SearchLogging("how do I start the proxy")
    )

    assert response["search_query"] == "how do I start the proxy"
    assert [(result["score"], result["content"][0]["text"], result["attributes"]) for result in response["data"]] == [
        (0.42, "Run litellm --config config.yaml", metadata)
    ]


@pytest.mark.parametrize("body", [[], [{"retrievalResults": []}], "retrievalResults"])
def test_search_response_that_is_not_a_json_object_raises_a_bedrock_error(body: object) -> None:
    with pytest.raises(BedrockError) as raised:
        BedrockVectorStoreConfig().transform_search_vector_store_response(
            httpx.Response(200, json=body), _SearchLogging("query")
        )

    assert raised.value.status_code == 200


SIMULATED_DEFAULT_PAGE: Final = 5
MODALITY_KEY: Final = "x-amz-bedrock-kb-source-file-modality"
IMAGE_EXCLUSION: Final = {"notIn": {"key": MODALITY_KEY, "value": ["IMAGE"]}}
RERANKING: Final = {
    "type": "BEDROCK_RERANKING_MODEL",
    "bedrockRerankingConfiguration": {
        "modelConfiguration": {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.rerank-v1:0"}
    },
}


def _ranked_hits(kinds: str, teams: str) -> list[dict[str, object]]:
    return [
        {
            "content": {"type": "IMAGE", "byteContent": "data:image/jpeg;base64,/9j/"}
            if kind in "Iu"
            else {"type": "AUDIO", "byteContent": "data:audio/mpeg;base64,SUQz"}
            if kind == "A"
            else {"type": "TEXT", "text": f"text at rank {rank}"},
            "metadata": {"team": team}
            | ({} if kind == "u" else {MODALITY_KEY: {"T": "TEXT", "a": "AUDIO", "A": "AUDIO"}.get(kind, "IMAGE")}),
            "score": 1 - rank / 1000,
        }
        for rank, (kind, team) in enumerate(zip(kinds, teams or "a" * len(kinds), strict=True))
    ]


def _matches(hit: dict[str, object], aws_filter: dict[str, object]) -> bool:
    if "andAll" in aws_filter:
        return all(_matches(hit, member) for member in aws_filter["andAll"])
    if "orAll" in aws_filter:
        return any(_matches(hit, member) for member in aws_filter["orAll"])
    if "notIn" in aws_filter:
        return hit["metadata"].get(aws_filter["notIn"]["key"]) not in aws_filter["notIn"]["value"]
    if "notEquals" in aws_filter:
        return hit["metadata"].get(aws_filter["notEquals"]["key"]) != aws_filter["notEquals"]["value"]
    condition: Final = aws_filter["equals"]
    return hit["metadata"].get(condition["key"]) == condition["value"]


def _levels(aws_filter: object) -> int:
    if not isinstance(aws_filter, dict) or not ({"andAll", "orAll"} & aws_filter.keys()):
        return 0
    return 1 + max(_levels(member) for member in aws_filter.get("andAll", aws_filter.get("orAll")))


def _conditions(aws_filter: object) -> int:
    if not isinstance(aws_filter, dict):
        return 0
    members: Final = aws_filter.get("andAll", aws_filter.get("orAll"))
    return 1 if members is None else sum(_conditions(member) for member in members)


def _has_a_lone_member(aws_filter: object) -> bool:
    if not isinstance(aws_filter, dict) or not ({"andAll", "orAll"} & aws_filter.keys()):
        return False
    members: Final = aws_filter.get("andAll", aws_filter.get("orAll"))
    return len(members) < 2 or any(_has_a_lone_member(member) for member in members)


class _Clock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def monotonic(self) -> float:
        return self.seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    controlled: Final = _Clock()
    monkeypatch.setattr(llm_http_handler, "time", controlled)
    return controlled


class _MultimodalKnowledgeBase:
    def __init__(
        self,
        kinds: str,
        teams: str = "",
        failing_filters: bool = False,
        follow_up_kinds: str = "",
        first_answer_seconds: float = 0,
        clock: _Clock | None = None,
    ) -> None:
        self.hits: Final = _ranked_hits(kinds, teams)
        self.follow_up_hits: Final = _ranked_hits(follow_up_kinds, "") if follow_up_kinds else None
        self.failing_filters: Final = failing_filters
        self.first_answer_seconds: Final = first_answer_seconds
        self.clock: Final = clock
        self.searches: Final[list[dict[str, object]]] = []
        self.timeouts: Final[list[Mapping[str, object]]] = []
        self.knowledge_base_id: Final = uuid4().hex[:10].upper()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        search: Final = json.loads(request.read()).get("retrievalConfiguration", {}).get("vectorSearchConfiguration", {})
        self.searches.append(search)
        self.timeouts.append(request.extensions.get("timeout", {}))
        if len(self.searches) == 1 and self.clock is not None:
            self.clock.seconds += self.first_answer_seconds
        aws_filter: Final = search.get("filter")
        if aws_filter is not None and self.failing_filters:
            return httpx.Response(400, json={"message": "filter rejected"})
        if _levels(aws_filter) > 2:
            return httpx.Response(400, json={"message": "You can't nest more than 2 levels of filtering"})
        if _has_a_lone_member(aws_filter):
            return httpx.Response(400, json={"message": "Member must have length greater than or equal to 2"})
        if _conditions(aws_filter) > 100:
            return httpx.Response(400, json={"message": "Filter must have at most 100 constraints"})
        if self.follow_up_hits is not None and len(self.searches) > 1:
            return httpx.Response(200, json={"retrievalResults": self.follow_up_hits})
        matching: Final = [hit for hit in self.hits if aws_filter is None or _matches(hit, aws_filter)]
        return httpx.Response(
            200, json={"retrievalResults": matching[: int(search.get("numberOfResults", SIMULATED_DEFAULT_PAGE))]}
        )


async def _search_multimodal_knowledge_base(
    asynchronous: bool, knowledge_base: _MultimodalKnowledgeBase, **search: object
) -> list[str]:
    request_kwargs: Final = {
        "vector_store_id": knowledge_base.knowledge_base_id,
        "query": "red circle",
        "custom_llm_provider": "bedrock",
        "aws_access_key_id": "test_access_key",
        "aws_secret_access_key": "test_secret_key",
        "aws_region_name": "us-east-1",
        **search,
    }
    response: Final = (
        await litellm.vector_stores.asearch(
            **request_kwargs, client=AsyncHTTPHandler(transport=httpx.MockTransport(knowledge_base))
        )
        if asynchronous
        else litellm.vector_stores.search(
            **request_kwargs, client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(knowledge_base)))
        )
    )
    return [
        content["text"] if content["type"] == "text" else content["type"]
        for result in response["data"]
        for content in result["content"]
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("kinds", "search", "expected"),
    [
        ("IIITT", {"max_num_results": 2}, ["text at rank 3", "text at rank 4"]),
        ("ITTT", {"max_num_results": 1}, ["text at rank 1"]),
        ("ITIIIIIIIIIIT", {"max_num_results": 2}, ["text at rank 1", "text at rank 12"]),
        ("IIIIITTTTTT", {}, [f"text at rank {rank}" for rank in range(5, 10)]),
        (
            "IIITT",
            {"extra_body": {"retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": 2}}}},
            ["text at rank 3", "text at rank 4"],
        ),
        ("IIT", {"max_num_results": 2}, ["text at rank 2"]),
        ("I" * 150 + "T", {"max_num_results": 1}, ["text at rank 150"]),
        ("IIITT", {"max_num_results": 2.0}, ["text at rank 3", "text at rank 4"]),
    ],
)
@pytest.mark.asyncio
async def test_text_search_returns_the_top_text_hits_when_image_hits_fill_the_page(
    asynchronous: bool, kinds: str, search: dict[str, object], expected: list[str]
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase(kinds)

    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, **search)

    assert hits == expected
    assert len(knowledge_base.searches) == 2


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_text_search_follow_up_keeps_the_callers_own_filter(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IITTT", teams="aaaba")

    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, filters={"type": "eq", "key": "team", "value": "a"}
    )

    assert hits == ["text at rank 2", "text at rank 4"]
    assert knowledge_base.searches[1]["filter"] == {
        "andAll": [knowledge_base.searches[0]["filter"], IMAGE_EXCLUSION]
    }


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("kinds", "search", "expected"),
    [
        ("TTTTT", {"max_num_results": 2}, ["text at rank 0", "text at rank 1"]),
        ("IIITT", {"max_num_results": 2, "query": "", "query_image": QUERY_IMAGE}, ["image", "image"]),
        ("TTI", {"max_num_results": 5}, ["text at rank 0", "text at rank 1"]),
        ("uuuTT", {"max_num_results": 2}, []),
        ("cIITT", {"max_num_results": 2}, ["text at rank 0"]),
        ("IIITT", {"max_num_results": 2.5}, []),
        (
            "ITTT",
            {
                "max_num_results": 1,
                "extra_body": {
                    "retrievalConfiguration": {"vectorSearchConfiguration": {"rerankingConfiguration": RERANKING}}
                },
            },
            [],
        ),
    ],
)
@pytest.mark.asyncio
async def test_search_that_drops_nothing_reranks_or_cannot_filter_by_modality_sends_one_request(
    asynchronous: bool, kinds: str, search: dict[str, object], expected: list[str]
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase(kinds)

    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, **search)

    assert hits == expected
    assert len(knowledge_base.searches) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "knowledge_base_options",
    [{"failing_filters": True}, {"follow_up_kinds": "I"}],
    ids=["follow_up_rejected", "follow_up_keeps_fewer_hits"],
)
@pytest.mark.asyncio
async def test_text_search_keeps_its_first_page_when_the_follow_up_does_not_help(
    asynchronous: bool, knowledge_base_options: dict[str, object]
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("ITIIT", **knowledge_base_options)

    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)

    assert hits == ["text at rank 1"]
    assert len(knowledge_base.searches) == 2


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_text_search_follow_up_logs_the_request_the_caller_sent(asynchronous: bool) -> None:
    logging_obj: Final = Logging(
        model="",
        messages=[],
        stream=False,
        call_type="vector_store_search",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="bedrock-text-search-follow-up",
        function_id="bedrock-text-search-follow-up",
    )

    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, _MultimodalKnowledgeBase("IIITT"), max_num_results=2, litellm_logging_obj=logging_obj
    )

    assert hits == ["text at rank 3", "text at rank 4"]
    logged: Final = logging_obj.model_call_details["additional_args"]["complete_input_dict"]
    logged_search: Final = (json.loads(logged) if isinstance(logged, str) else logged)["retrievalConfiguration"]
    assert logged_search == {"vectorSearchConfiguration": {"numberOfResults": 2}}
    assert logging_obj.model_call_details["retried_request_body"]["retrievalConfiguration"] == {
        "vectorSearchConfiguration": {"numberOfResults": 2, "filter": IMAGE_EXCLUSION}
    }


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("timeout", [5, "5", httpx.Timeout(5)], ids=["seconds", "numeric_string", "httpx_timeout"])
@pytest.mark.asyncio
async def test_text_search_follow_up_only_gets_the_time_left_of_the_callers_timeout(
    asynchronous: bool, timeout: float | httpx.Timeout, clock: _Clock
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT", first_answer_seconds=0.3, clock=clock)

    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, timeout=timeout
    )

    assert hits == ["text at rank 3", "text at rank 4"]
    assert float(knowledge_base.timeouts[0]["read"]) == 5
    assert knowledge_base.timeouts[1]["read"] == pytest.approx(4.7)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_text_search_sends_no_follow_up_once_the_callers_timeout_is_spent(
    asynchronous: bool, clock: _Clock
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT", first_answer_seconds=0.3, clock=clock)

    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2, timeout=0.2)

    assert hits == []
    assert len(knowledge_base.searches) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_text_search_follow_up_keeps_the_callers_connect_and_pool_limits(
    asynchronous: bool, clock: _Clock
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT", first_answer_seconds=0.3, clock=clock)

    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, timeout=httpx.Timeout(5, connect=0.1, pool=0.1)
    )

    assert hits == ["text at rank 3", "text at rank 4"]
    assert (knowledge_base.timeouts[1]["connect"], knowledge_base.timeouts[1]["pool"]) == (0.1, 0.1)
    assert knowledge_base.timeouts[1]["read"] == pytest.approx(4.7)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kinds", ["IIITT", "TTTTT"], ids=["follow_up", "no_follow_up"])
@pytest.mark.asyncio
async def test_text_search_with_a_timeout_that_is_not_a_number_still_searches(asynchronous: bool, kinds: str) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase(kinds)

    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, timeout="soon"
    )

    assert len(hits) == 2


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_later_text_searches_on_a_filled_store_send_the_text_filter_first(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITTTT", teams="aaaaaba")

    first: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)
    later: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, filters={"type": "eq", "key": "team", "value": "a"}
    )
    image_search: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, query="", query_image=QUERY_IMAGE
    )

    assert first == ["text at rank 3", "text at rank 4"]
    assert later == ["text at rank 3", "text at rank 4"]
    assert image_search == ["image", "image"]
    assert [search.get("filter") for search in knowledge_base.searches] == [
        None,
        IMAGE_EXCLUSION,
        {"andAll": [{"equals": {"key": "team", "value": "a"}}, IMAGE_EXCLUSION]},
        None,
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_store_whose_follow_up_failed_gets_no_second_follow_up_right_away(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT", failing_filters=True)

    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)
    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)

    assert hits == []
    assert [search.get("filter") for search in knowledge_base.searches] == [None, IMAGE_EXCLUSION, None]


class _FollowUpsWaitForEveryFirstSearch:
    def __init__(self, knowledge_base: _MultimodalKnowledgeBase, searches: int, hold_later_first_pages: bool) -> None:
        self.knowledge_base: Final = knowledge_base
        self.knowledge_base_id: Final = knowledge_base.knowledge_base_id
        self.searches: Final = searches
        self.hold_later_first_pages: Final = hold_later_first_pages
        self.every_first_search_sent: Final = asyncio.Event()
        self.filled: Final = asyncio.Event()
        self.unfiltered_requests: Final[list[httpx.Request]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        search: Final = json.loads(request.read()).get("retrievalConfiguration", {}).get("vectorSearchConfiguration", {})
        if search.get("filter") is not None:
            await self.every_first_search_sent.wait()
            return self.knowledge_base(request)
        self.unfiltered_requests.append(request)
        if len(self.unfiltered_requests) == self.searches:
            self.every_first_search_sent.set()
        if self.hold_later_first_pages and len(self.unfiltered_requests) > 1:
            await self.filled.wait()
        return self.knowledge_base(request)


@pytest.mark.asyncio
async def test_searches_already_in_flight_on_an_unproven_store_send_one_follow_up_between_them() -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT")
    transport: Final = _FollowUpsWaitForEveryFirstSearch(knowledge_base, searches=4, hold_later_first_pages=False)

    pages: Final = await asyncio.gather(
        *(_search_multimodal_knowledge_base(True, transport, max_num_results=2) for _ in range(4))
    )

    assert sorted(pages) == [[], [], [], ["text at rank 3", "text at rank 4"]]
    assert len(knowledge_base.searches) == len(pages) + 1


@pytest.mark.asyncio
async def test_searches_sent_before_a_store_fills_return_their_short_page_without_a_follow_up() -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT")
    transport: Final = _FollowUpsWaitForEveryFirstSearch(knowledge_base, searches=4, hold_later_first_pages=True)
    searches: Final = [
        asyncio.create_task(_search_multimodal_knowledge_base(True, transport, max_num_results=2)) for _ in range(4)
    ]

    await asyncio.wait(searches, return_when=asyncio.FIRST_COMPLETED)
    transport.filled.set()
    pages: Final = await asyncio.gather(*searches)

    assert sorted(pages) == [[], [], [], ["text at rank 3", "text at rank 4"]]
    assert len(knowledge_base.searches) == len(pages) + 1


class _FirstFollowUpWaitsForALaterSearch:
    def __init__(self, knowledge_base: _MultimodalKnowledgeBase, clock: _Clock, later_by: float) -> None:
        self.knowledge_base: Final = knowledge_base
        self.knowledge_base_id: Final = knowledge_base.knowledge_base_id
        self.clock: Final = clock
        self.later_by: Final = later_by
        self.first_follow_up_sent: Final = asyncio.Event()
        self.later_search_done: Final = asyncio.Event()
        self.filtered_requests: Final[list[httpx.Request]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        search: Final = json.loads(request.read()).get("retrievalConfiguration", {}).get("vectorSearchConfiguration", {})
        if search.get("filter") is not None:
            self.filtered_requests.append(request)
            if len(self.filtered_requests) == 1:
                self.clock.seconds += self.later_by
                self.first_follow_up_sent.set()
                await self.later_search_done.wait()
        return self.knowledge_base(request)


@pytest.mark.asyncio
async def test_a_slow_follow_up_teaches_its_own_exclusion_after_a_newer_one_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe_clock: Final = _Clock()
    monkeypatch.setattr(bedrock_vector_store_transformation, "time", probe_clock)
    knowledge_base: Final = _MultimodalKnowledgeBase("IATTT")
    transport: Final = _FirstFollowUpWaitsForALaterSearch(
        knowledge_base, probe_clock, later_by=bedrock_vector_store_transformation._PROBE_AGAIN_AFTER_SECONDS + 1
    )

    async def search_after_the_probe_window() -> list[str]:
        await transport.first_follow_up_sent.wait()
        hits: Final = await _search_multimodal_knowledge_base(True, transport, max_num_results=1)
        transport.later_search_done.set()
        return hits

    await asyncio.gather(
        _search_multimodal_knowledge_base(True, transport, max_num_results=2), search_after_the_probe_window()
    )
    searched_before: Final = len(knowledge_base.searches)
    hits: Final = await _search_multimodal_knowledge_base(True, transport, max_num_results=2)

    assert hits == ["text at rank 2", "text at rank 3"]
    assert knowledge_base.searches[searched_before:] == [
        {"numberOfResults": 2, "filter": {"notIn": {"key": MODALITY_KEY, "value": ["AUDIO", "IMAGE"]}}}
    ]


NESTED_FILTER: Final = {
    "type": "or",
    "filters": [
        {"type": "and", "filters": [{"type": "eq", "key": "team", "value": "a"}, {"type": "ne", "key": "team", "value": "b"}]},
        {"type": "eq", "key": "team", "value": "a"},
    ],
}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_caller_or_holding_an_and_gets_the_exclusion_in_each_branch(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT")

    unproven: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, filters=NESTED_FILTER
    )
    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)
    proven: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, filters=NESTED_FILTER
    )

    assert unproven == ["text at rank 3", "text at rank 4"]
    assert proven == ["text at rank 3", "text at rank 4"]
    assert all(_levels(search.get("filter")) <= 2 for search in knowledge_base.searches)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "rejected_filter",
    [
        {"andAll": [{"equals": {"key": "team", "value": "a"}}]},
        {
            "orAll": [
                {"equals": {"key": "team", "value": "a"}},
                {
                    "orAll": [
                        {"equals": {"key": "team", "value": "b"}},
                        {"andAll": [{"notEquals": {"key": "team", "value": "c"}}, {"notEquals": {"key": "team", "value": "d"}}]},
                    ]
                },
            ]
        },
    ],
    ids=["and_with_one_condition", "three_levels"],
)
@pytest.mark.asyncio
async def test_a_filter_bedrock_rejects_stays_rejected_after_the_worker_learns_the_store(
    asynchronous: bool, rejected_filter: dict[str, object]
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT")
    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)

    with pytest.raises(litellm.BadRequestError):
        await _search_multimodal_knowledge_base(
            asynchronous,
            knowledge_base,
            max_num_results=2,
            extra_body={"retrievalConfiguration": {"vectorSearchConfiguration": {"filter": rejected_filter}}},
        )

    assert knowledge_base.searches[-1]["filter"] == rejected_filter


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_filter_at_bedrocks_condition_limit_is_still_answered_after_the_worker_learns_the_store(
    asynchronous: bool,
) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("ITIIT", teams="aaaaa")
    largest_filter: Final = {"andAll": [{"notEquals": {"key": "team", "value": f"z{n}"}} for n in range(100)]}
    search: Final = {
        "max_num_results": 2,
        "extra_body": {"retrievalConfiguration": {"vectorSearchConfiguration": {"filter": largest_filter}}},
    }

    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)
    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, **search)

    assert hits == ["text at rank 1"]
    assert [_conditions(search.get("filter")) for search in knowledge_base.searches] == [0, 1, 100]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_caller_or_holding_an_or_gets_a_full_page(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT")
    or_of_or: Final = {
        "orAll": [
            {"orAll": [{"equals": {"key": "team", "value": "a"}}, {"equals": {"key": "team", "value": "b"}}]},
            {"equals": {"key": "team", "value": "c"}},
        ]
    }

    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous,
        knowledge_base,
        max_num_results=2,
        extra_body={"retrievalConfiguration": {"vectorSearchConfiguration": {"filter": or_of_or}}},
    )

    assert hits == ["text at rank 3", "text at rank 4"]
    assert all(_levels(search.get("filter")) <= 2 for search in knowledge_base.searches)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_the_image_exclusion_joins_a_caller_and_filter_instead_of_nesting_it(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITTTT", teams="aaaaaba")
    caller_filter: Final = {
        "type": "and",
        "filters": [{"type": "eq", "key": "team", "value": "a"}, {"type": "ne", "key": "team", "value": "z"}],
    }

    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)
    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, filters=caller_filter
    )

    assert hits == ["text at rank 3", "text at rank 4"]
    sent: Final = knowledge_base.searches[-1]["filter"]
    assert sent["andAll"][-1] == IMAGE_EXCLUSION
    assert _levels(sent) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_store_reached_through_a_differently_spelled_endpoint_is_still_remembered(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IIITT")
    endpoint: Final = "https://BEDROCK-AGENT-RUNTIME.us-east-1.amazonaws.com:443"

    await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, aws_bedrock_runtime_endpoint=endpoint
    )
    hits: Final = await _search_multimodal_knowledge_base(
        asynchronous, knowledge_base, max_num_results=2, aws_bedrock_runtime_endpoint=endpoint
    )

    assert hits == ["text at rank 3", "text at rank 4"]
    assert [search.get("filter") for search in knowledge_base.searches] == [None, IMAGE_EXCLUSION, IMAGE_EXCLUSION]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_follow_up_that_found_fewer_hits_teaches_the_worker_nothing(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("ITIIT", follow_up_kinds="I")

    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)
    await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)

    assert knowledge_base.searches[2].get("filter") is None


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_text_from_an_audio_file_stays_in_the_filled_page(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("aIITT")

    hits: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=2)

    assert hits == ["text at rank 0", "text at rank 3"]
    assert knowledge_base.searches[1]["filter"] == IMAGE_EXCLUSION


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_a_worker_that_learned_images_also_learns_audio_when_audio_hits_fill_the_page(asynchronous: bool) -> None:
    knowledge_base: Final = _MultimodalKnowledgeBase("IATTT")

    first: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=1)
    second: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=1)
    third: Final = await _search_multimodal_knowledge_base(asynchronous, knowledge_base, max_num_results=1)

    assert (first, second, third) == ([], ["text at rank 2"], ["text at rank 2"])
    both: Final = {"notIn": {"key": MODALITY_KEY, "value": ["AUDIO", "IMAGE"]}}
    assert [search.get("filter") for search in knowledge_base.searches] == [
        None,
        IMAGE_EXCLUSION,
        IMAGE_EXCLUSION,
        {"andAll": [IMAGE_EXCLUSION, {"notIn": {"key": MODALITY_KEY, "value": ["AUDIO"]}}]},
        both,
    ]
