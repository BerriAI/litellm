"""Local stand-ins for hosted MCP providers, answering as the real ones answered on 2026-12-19.

Recorded without a credential from https://learn.microsoft.com/api/mcp, https://knowledge-mcp.global.api.aws,
https://mcp.deepwiki.com/mcp and https://mcp.slack.com/mcp. Descriptions and long texts are cut short; names, schemas,
key sets, session headers and framing are as received. A refused GET keeps only its status and `Allow`, and Microsoft
Learn's empty 202 has no content type where this one has. A request that was not recorded fails the test that sent it,
and so does one without the session it was given, which the real ones let through.
"""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

from e2e import mcp_provider
from e2e.mcp_provider import Provider
from pydantic import JsonValue, TypeAdapter

from tests.integration._support.wire import Reply, Request, wire_server

JsonObject = dict[str, JsonValue]

_MESSAGE: Final = TypeAdapter(JsonObject)
_CLIENT_CHOOSES: Final = frozenset(("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"))
_NOT_ALLOWED: Final = Reply(status=405, body=b"", headers=MappingProxyType({"Allow": "POST"}))


def _event(message: bytes) -> Reply:
    return Reply(content_type="text/event-stream", body=b"event: message\ndata: " + message + b"\n\n")


def _crlf_event(message: bytes) -> Reply:
    return Reply(content_type="text/event-stream", body=b"event: message\r\ndata: " + message + b"\r\n\r\n")


def _plain(message: bytes) -> Reply:
    return Reply(body=message)


@dataclass(frozen=True, slots=True)
class FakeProvider:
    """`protocol` is the version the server insists on, or None when it takes the client's."""

    real: Provider
    protocol: str | None
    frame: Callable[[bytes], Reply]
    handshake: JsonObject
    tools: tuple[JsonObject, ...]
    result: JsonObject
    session: Callable[[], str] | None = None
    repeats_session: bool = False
    end_session: Reply = field(default=_NOT_ALLOWED)
    refused_get: Reply = field(default=Reply(status=405, body=b""))

    @property
    def name(self) -> str:
        return self.real.name

    @contextmanager
    def open(self) -> Generator[Provider]:
        opened: Final = replace(self, session=None if self.session is None else lru_cache(self.session))
        with wire_server(opened.answer) as wire:
            yield replace(self.real, url=wire.url + urlsplit(self.real.url).path)

    def answer(self, request: Request) -> Reply:
        if request.method == "GET":
            return self.refused_get
        if request.method == "DELETE":
            return self.end_session
        message: Final = _MESSAGE.validate_json(request.body)
        sent: Final = request.headers.get("mcp-session-id")
        if self.session is not None and message["method"] != "initialize" and sent != self.session():
            raise AssertionError(f"{self.name} got {message['method']} without the session it gave out")
        reply: Final = (
            self.frame(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": self._result(message)}).encode())
            if "id" in message
            else Reply(status=202, body=b"")
        )
        return replace(reply, headers=self._session_header(message, sent))

    def _session_header(self, message: JsonObject, sent: str | None) -> Mapping[str, str]:
        if self.session is not None and message["method"] == "initialize":
            return {"Mcp-Session-Id": self.session()}
        return {"Mcp-Session-Id": sent} if self.repeats_session and sent is not None else {}

    def _result(self, message: JsonObject) -> JsonObject:
        params: Final = message.get("params")
        question: Final = self.real.question
        match message["method"], params:
            case "initialize", {"protocolVersion": str(asked)} if self.protocol or asked in _CLIENT_CHOOSES:
                return {"protocolVersion": self.protocol or asked, **self.handshake}
            case "tools/list", _:
                return {"tools": list(self.tools)}
            case "prompts/list", _:
                return {"prompts": []}
            case "resources/list", _:
                return {"resources": []}
            case "resources/templates/list", _:
                return {"resourceTemplates": []}
            case "tools/call", {"name": question.name, "arguments": arguments} if arguments == question.arguments:
                return self.result
            case _:
                raise AssertionError(f"{self.name} was never recorded answering {message}")


def _learn_session() -> str:
    claims: Final = {"clientInfo": {"name": "mcp-client", "version": "1"}, "userIdClaim": str(uuid.uuid4())}
    return base64.b64encode(json.dumps(claims).encode()).decode()


def _learn_tool(name: str, title: str, description: str, arguments: JsonObject, **schemas: JsonValue) -> JsonObject:
    return {
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": arguments,
        **schemas,
        "annotations": {"title": title, "destructiveHint": False, "idempotentHint": True, "readOnlyHint": True},
    }


def _learn_results(fields: JsonObject) -> JsonObject:
    item: Final[JsonObject] = {"type": "object", "properties": fields}
    return {"type": "object", "properties": {"results": {"type": "array", "items": item}}}


_LEARN_ANSWER: Final[JsonObject] = {
    "results": [
        {
            "title": "Access tiers for blob data",
            "content": "# Access tiers for blob data\nData stored in the cloud grows.",
            "contentUrl": "https://learn.microsoft.com/azure/storage/blobs/access-tiers-overview",
        }
    ]
}

MICROSOFT_LEARN: Final = FakeProvider(
    real=mcp_provider.MICROSOFT_LEARN,
    protocol=None,
    frame=_event,
    session=_learn_session,
    repeats_session=True,
    handshake={
        "capabilities": {"logging": {}, "prompts": {}, "resources": {}, "tools": {}},
        "serverInfo": {"name": "Microsoft Learn MCP Server", "version": "1.0.0"},
        "instructions": "# Microsoft Learn MCP Server\r\n\r\nThis server gives structured access to documentation.",
    },
    tools=(
        _learn_tool(
            "microsoft_docs_search",
            "Microsoft Docs Search",
            "Search official Microsoft/Azure documentation for a user's query.\n\n## Follow-up Pattern\nUse fetch.",
            {
                "type": "object",
                "properties": {"query": {"description": "a query or topic", "type": "string", "default": None}},
            },
            outputSchema=_learn_results(
                {
                    "id": {"type": ["string", "null"]},
                    "title": {"type": "string"},
                    "content": {"type": ["string", "null"]},
                    "contentUrl": {"type": "string"},
                    "content_omitted": {"type": "boolean"},
                    "extensionData": {"type": ["object", "null"]},
                }
            ),
        ),
        _learn_tool(
            "microsoft_docs_fetch",
            "Microsoft Docs Fetch",
            "Fetch and convert a Microsoft Learn documentation webpage to markdown format.",
            {
                "type": "object",
                "properties": {"url": {"description": "URL of the page to read", "type": "string"}},
                "required": ["url"],
            },
        ),
        _learn_tool(
            "microsoft_code_sample_search",
            "Microsoft Code Sample Search",
            "Search for code snippets and examples in official Microsoft Learn documentation.",
            {
                "type": "object",
                "properties": {
                    "query": {"description": "a descriptive query", "type": "string"},
                    "language": {"description": "Optional language", "type": "string", "default": None},
                },
                "required": ["query"],
            },
            outputSchema=_learn_results(
                {
                    "description": {"type": "string"},
                    "codeSnippet": {"type": ["string", "null"]},
                    "link": {"type": "string"},
                    "language": {"type": "string"},
                    "content_omitted": {"type": "boolean"},
                }
            ),
        ),
    ),
    result={
        "content": [{"type": "text", "text": json.dumps(_LEARN_ANSWER)}],
        "structuredContent": _LEARN_ANSWER,
    },
)


def _aws_tool(name: str, description: str, properties: JsonObject, required: list[JsonValue]) -> JsonObject:
    return {
        "name": name,
        "description": description,
        "annotations": {"readOnlyHint": True, "openWorldHint": False, "destructiveHint": False},
        "inputSchema": {"type": "object", "properties": properties, "required": required},
    }


def _text(description: str) -> JsonObject:
    return {"type": "string", "description": description}


def _texts(description: str) -> JsonObject:
    return {"type": "array", "items": {"type": "string"}, "description": description}


AWS_KNOWLEDGE: Final = FakeProvider(
    real=mcp_provider.AWS_KNOWLEDGE,
    protocol="2025-03-26",
    frame=_plain,
    session=lambda: str(uuid.uuid4()),
    end_session=Reply(body=b""),
    handshake={
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "AWSKnowledgeMCP", "version": "1.0.0"},
    },
    tools=(
        _aws_tool(
            "aws___read_documentation",
            "Fetch full AWS doc pages as markdown.\n\nInput: `requests: [{url, max_length?, start_index?}]`.",
            {
                "requests": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "url": _text("Doc URL with allow-listed prefix; use exact URL from search."),
                            "max_length": {"type": "integer", "description": "Chars returned (default 10000)."},
                            "start_index": {"type": "integer", "description": "Char offset (default 0)."},
                        },
                        "required": ["url"],
                    },
                    "description": "List of `{url, max_length?, start_index?}`. Batch 2-5.",
                }
            },
            [],
        ),
        _aws_tool(
            "aws___search_documentation",
            "AWS docs search.",
            {
                "limit": {"type": "integer", "description": "Maximum number of results to return (default 4)."},
                "search_phrase": _text("Keywords; preserve exact error strings and all task terms verbatim."),
                "topics": {
                    "type": "array",
                    "items": {"type": "string", "description": "topic name"},
                    "description": 'Default ["general"].',
                },
            },
            ["search_phrase"],
        ),
        _aws_tool("aws___list_regions", "Retrieve a list of all AWS regions.", {}, []),
        _aws_tool(
            "aws___get_regional_availability",
            "AWS resource availability per region.",
            {
                "regions": _texts("AWS region codes (max 10)."),
                "resource_type": _text("Required: 'product' | 'api' | 'cfn'."),
                "filters": _texts("Use exact AWS product or sub-feature name."),
                "next_token": _text("Pagination token. Single-region, no filters only."),
                "region": _text("Unused; use `regions`."),
            },
            ["resource_type"],
        ),
        _aws_tool(
            "aws___retrieve_skill",
            "Retrieve an AWS skill (workflows, references).",
            {
                "file": _text("Optional file path within the skill, copied as cited."),
                "skill_name": _text("Required. Exact `skill_name` from a search_documentation result."),
            },
            ["skill_name"],
        ),
    ),
    result={
        "isError": False,
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {"content": {"result": [{"region_id": "af-south-1", "region_long_name": "Africa (Cape Town)"}]}}
                ),
            }
        ],
    },
)


def _deepwiki_tool(name: str, title: str, description: str, properties: JsonObject) -> JsonObject:
    return {
        "_meta": {"fastmcp": {"tags": []}},
        "description": description,
        "inputSchema": {
            "properties": properties,
            "required": list(properties),
            "type": "object",
            "additionalProperties": False,
        },
        "name": name,
        "outputSchema": {
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
            "type": "object",
            "x-fastmcp-wrap-result": True,
        },
        "title": title,
    }


_REPOSITORY: Final[JsonObject] = {
    "description": 'GitHub repository in owner/repo format (e.g. "facebook/react").',
    "type": "string",
}
_PAGES: Final = "Available pages for octocat/Hello-World:\n\n- 1 Overview\n- 2 Getting Started"

DEEPWIKI: Final = FakeProvider(
    real=mcp_provider.DEEPWIKI,
    protocol=None,
    frame=_crlf_event,
    end_session=Reply(
        status=405,
        body=b'{"jsonrpc":"2.0","id":null,"error":{"code":-32600,'
        b'"message":"Method Not Allowed: Session termination not supported"}}',
    ),
    refused_get=Reply(status=405, body=b"", headers=MappingProxyType({"Allow": "POST, DELETE"})),
    handshake={
        "capabilities": {
            "logging": {},
            "prompts": {"listChanged": True},
            "resources": {"subscribe": False, "listChanged": True},
            "tools": {"listChanged": True},
        },
        "serverInfo": {"name": "DeepWiki", "version": "4.0.2"},
        "instructions": "DeepWiki MCP provides AI-powered documentation for GitHub repositories.",
    },
    tools=(
        _deepwiki_tool(
            "ask_wiki_question",
            "Ask Wiki Question",
            "Ask any question about a GitHub repository's codebase and get an AI-powered answer\ngrounded in its DeepWiki.",
            {
                "repoName": {
                    "anyOf": [{"type": "string"}, {"items": {"type": "string"}, "type": "array"}],
                    "description": "GitHub repository or list of repositories (max 10) in owner/repo format.",
                },
                "question": {"description": "The question to ask about the repository.", "type": "string"},
            },
        ),
        _deepwiki_tool(
            "read_wiki_contents",
            "Read Wiki Contents",
            "View documentation about a GitHub repository.",
            {"repoName": _REPOSITORY},
        ),
        _deepwiki_tool(
            "read_wiki_structure",
            "Read Wiki Structure",
            "Get a list of documentation topics for a GitHub repository.",
            {"repoName": _REPOSITORY},
        ),
    ),
    result={
        "_meta": {"fastmcp": {"wrap_result": True}},
        "content": [{"text": _PAGES, "type": "text"}],
        "isError": False,
        "structuredContent": {"result": _PAGES},
    },
)


@contextmanager
def slack_without_a_token() -> Generator[str]:
    """Slack's refusal and the sign-in document it points to. Yields the MCP URL."""

    def answer(request: Request) -> Reply:
        origin: Final = f"http://{request.headers['host']}"
        if request.target == "/mcp":
            return Reply(
                status=401,
                body=b'{"jsonrpc":"2.0","id":null,"error":{"code":-32001,"message":"missing_authorization_header"}}',
                headers={
                    "WWW-Authenticate": f'Bearer resource_metadata="{origin}/.well-known/oauth-protected-resource"'
                },
            )
        if request.target == "/.well-known/oauth-protected-resource":
            return Reply(
                body=json.dumps(
                    {
                        "resource": origin,
                        "authorization_servers": [origin],
                        "bearer_methods_supported": ["header", "form"],
                        "scopes_supported": ["channels:history", "channels:read", "search:read.public"],
                        "resource_name": "Slack API",
                        "resource_documentation": "https://api.slack.com",
                        "tls_client_certificate_bound_access_tokens": False,
                    }
                ).encode()
            )
        return Reply(status=404, content_type="text/html; charset=utf-8", body=b"<!DOCTYPE html>")

    with wire_server(answer) as wire:
        yield wire.url + "/mcp"
