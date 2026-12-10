"""Which dataplane routes the passthrough may carry. Management only, never auth bootstrap or inference.

Every route a dataplane mounts is either allowed or denied by a family with a reason. A path matching none of
them is denied as unclassified, and the route parity test fails when a mounted route lands there.
"""

from dataclasses import dataclass
from typing import Final
from urllib.parse import unquote


@dataclass(frozen=True, slots=True)
class RouteFamily:
    reason: str
    prefixes: tuple[str, ...]


GUARDED_FAMILIES: Final = (
    RouteFamily(
        "auth bootstrap and OAuth routes never go through the control plane",
        (
            "/login",
            "/logout",
            "/sso/",
            "/token",
            "/oauth/",
            "/authorize",
            "/register",
            "/revoke",
            "/introspect",
            "/callback",
            "/invitation/",
            "/onboarding/",
            "/session/",
            "/fallback/login",
            "/key/service-account/generate",
            "/api/plugins/auth-token",
            "/liteadmin/slack/connect/",
            "/moyai/connect/",
            "/mcp/oauth",
            "/claude_code_gateway/oauth/",
            "/claude_code_gateway/.well-known/",
        ),
    ),
    RouteFamily(
        "per-user MCP credentials stay on the dataplane the user calls",
        ("/v1/mcp/user-credentials", "/v1/mcp/user-env-vars"),
    ),
    RouteFamily(
        "dataplane config, debug and lifecycle routes act on one process and never go through the control plane",
        (
            "/health/drain",
            "/config/",
            "/debug/",
            "/utils/",
            "/lazy/",
            "/routes",
            "/otel-spans",
            "/memory-usage-in-mem-cache",
            "/memory-usage-in-mem-cache-items",
            "/v1/rust_control_plane/",
            "/v1/mcp/network/",
        ),
    ),
    RouteFamily(
        "guardrail apply, prompt test and AI helper routes run models, guardrails or code on caller input, "
        "which is dataplane traffic",
        (
            "/guardrails/test_custom_code",
            "/policy/templates/enrich",
            "/policy/templates/suggest",
            "/auto_router/test_routing",
            "/guardrails/apply_guardrail",
            "/apply_guardrail",
            "/policy/test",
            "/policy/templates/test",
            "/policies/test-pipeline",
            "/prompts/test",
        ),
    ),
    RouteFamily(
        "connection tests make the dataplane dial caller supplied endpoints",
        (
            "/health/test_connection",
            "/cache/settings/test",
            "/coordination_redis/settings/test",
            "/search_tools/test_connection",
            "/config_overrides/*/test_connection",
        ),
    ),
    RouteFamily(
        "file uploads are multipart and the passthrough only forwards JSON bodies",
        (
            "/upload/",
            "/claude-code/plugins/upload",
            "/skill-hub/skills/upload",
            "/skill-hub/skills/*/upload",
            "/skill-hub/submissions/*/upload",
        ),
    ),
)

MANAGEMENT_PREFIXES: Final = (
    "/key/",
    "/v2/key/",
    "/user/",
    "/v2/user/",
    "/team/",
    "/v2/team/",
    "/organization/",
    "/v2/organization/",
    "/customer/",
    "/end_user/",
    "/budget/",
    "/tag/",
    "/project/",
    "/model/",
    "/v1/model/",
    "/v2/model/",
    "/model_group/",
    "/model_access_group/",
    "/model_hub/",
    "/model-insights",
    "/access_group/",
    "/v1/access_group",
    "/v1/unified_access_group",
    "/credentials",
    "/credential",
    "/jwt/key/mapping/",
    "/guardrails/",
    "/v2/guardrails/",
    "/policy/",
    "/policies",
    "/prompts",
    "/v1/mcp/server",
    "/v1/mcp/access_groups",
    "/v1/mcp/discover",
    "/v1/mcp/make_public",
    "/v1/mcp/openapi-registry",
    "/v1/mcp/registry.json",
    "/v1/mcp/sessions",
    "/v1/mcp/tools",
    "/v1/mcp/toolset",
    "/v1/agents",
    "/v1/tool/",
    "/search_tools",
    "/vector_store/",
    "/v1/vector_store/",
    "/artifact/",
    "/skill-hub/",
    "/claude-code/plugins",
    "/subscription_accounts/",
    "/provider/budgets",
    "/spend/",
    "/global/",
    "/cost/",
    "/cost_optimization/",
    "/agent/daily/activity",
    "/gateway/daily/activity",
    "/gateway/errors/activity",
    "/wrapped/summary",
    "/compliance/",
    "/audit",
    "/management/v1/",
    "/active/callbacks",
    "/callbacks",
    "/alerting/",
    "/alerts",
    "/email/",
    "/add/allowed_ip",
    "/delete/allowed_ip",
    "/get/",
    "/update/",
    "/settings",
    "/router/",
    "/fallback",
    "/auto_router/",
    "/adaptive_router/",
    "/cache/",
    "/coordination_redis/",
    "/config_overrides/",
    "/cloudzero/",
    "/vantage/",
    "/telemetry/settings",
    "/telemetry/reports",
    "/reload/",
    "/schedule/",
)

HEALTH_READ_ROUTES: Final = frozenset({"/health/readiness", "/health/liveliness", "/health/liveness", "/health/latest"})

UNMANAGED_FAMILIES: Final = (
    RouteFamily(
        "only management routes are proxied, inference goes straight to the dataplane",
        (
            "/chat/",
            "/completions",
            "/embeddings",
            "/engines/",
            "/models",
            "/responses",
            "/messages",
            "/interactions",
            "/v1beta/",
            "/images/",
            "/audio/",
            "/videos",
            "/moderations",
            "/rerank",
            "/ocr",
            "/search",
            "/rag/",
            "/files",
            "/batches",
            "/fine_tuning/",
            "/containers",
            "/assistants",
            "/threads",
            "/vector_stores",
            "/indexes",
            "/realtime",
            "/live",
            "/memory",
            "/skills",
            "/evals",
            "/decisions",
            "/systemone",
            "/extraction",
            "/workflows/",
            "/litellm-chat/",
            "/queue/",
            "/traces",
            "/logs",
            "/agents",
            "/a2a",
            "/mcp",
            "/mcp-rest/",
            "/toolset/",
            "/claude_code_gateway/",
            "/api/event_logging/",
            "/backend-api/",
            "/antigravity/",
            "/anthropic",
            "/assemblyai",
            "/eu.assemblyai",
            "/azure",
            "/azure_ai",
            "/azure_speech",
            "/bedrock",
            "/bespoke",
            "/cohere",
            "/comprehendmedical",
            "/cursor",
            "/cursor-cli",
            "/deepgram",
            "/fal_ai",
            "/gemini",
            "/gigachat",
            "/langfuse",
            "/laya",
            "/milvus",
            "/mistral",
            "/nvidia_nim",
            "/openai",
            "/openai_passthrough",
            "/openrouter",
            "/opensearch",
            "/tinyfish",
            "/transcribe",
            "/vertex-ai",
            "/vertex_ai",
            "/vllm",
            "/watsonx",
            "/*/mcp",
            "/*/v1",
        ),
    ),
    RouteFamily(
        "health checks beyond readiness and liveness call providers or expose dataplane internals",
        ("/health", "/test"),
    ),
    RouteFamily(
        "UI assets, API docs and public discovery are served by each dataplane to its own clients",
        (
            "/",
            "/docs",
            "/redoc",
            "/ui",
            "/_next",
            "/litellm-asset-prefix/",
            "/openapi.json",
            "/swagger",
            "/scalar",
            "/robots.txt",
            "/get_favicon",
            "/get_image",
            "/get_logo_url",
            "/public/",
            "/.well-known/",
            "/litellm/.well-known/",
            "/api/plugins",
            "/plugin-proxy/",
            "/telemetry/ui_events",
            "/claude-code/marketplace.json",
        ),
    ),
    RouteFamily(
        "per MCP server OAuth routes never go through the control plane", ("/*/authorize", "/*/register", "/*/token")
    ),
    RouteFamily("Lens serves its own login, UI and collection API on each dataplane", ("/lens",)),
    RouteFamily("SCIM provisioning authenticates the identity provider against each dataplane", ("/scim/",)),
)

UNCLASSIFIED: Final = "route is not classified for the control plane passthrough, so it is denied"


@dataclass(frozen=True, slots=True)
class Allowed:
    path: str


@dataclass(frozen=True, slots=True)
class Denied:
    path: str
    reason: str


def _matches(path: str, prefix: str) -> bool:
    """Segment wise: ``/audit`` matches ``/audit`` and ``/audit/x`` but never ``/auditor``, ``*`` matches one
    segment, and ``/`` matches only the root."""
    if prefix == "/":
        return path == "/"
    wanted: Final = prefix.rstrip("/").split("/")
    actual: Final = path.split("/")
    return len(actual) >= len(wanted) and all(want in ("*", have) for want, have in zip(wanted, actual))


def _family_reason(path: str, families: tuple[RouteFamily, ...]) -> str | None:
    return next(
        (family.reason for family in families if any(_matches(path, prefix) for prefix in family.prefixes)), None
    )


def _normalize(raw_path: str) -> str | None:
    """Decode once and refuse anything still encoded, so the path we check is the path httpx sends."""
    decoded: Final = unquote(raw_path)
    if any(reserved in decoded for reserved in ("%", "?", "#", "\\")):
        return None
    path: Final = "/" + decoded.lstrip("/")
    return path[:-1] if path != "/" and path.endswith("/") and not path.endswith("//") else path


def decide(raw_path: str) -> Allowed | Denied:
    path: Final = _normalize(raw_path)
    if path is None:
        return Denied("/" + raw_path.lstrip("/"), "encoded or reserved path characters are not allowed")
    segments: Final = path.split("/")[1:]
    if any(segment in {".", ".."} for segment in segments) or "" in segments[:-1]:
        return Denied(path, "path traversal is not allowed")
    unversioned: Final = (
        "/" + "/".join(segments[1:]) if segments[0].startswith("v") and segments[0][1:].isdecimal() else path
    )
    guarded: Final = _family_reason(path, GUARDED_FAMILIES) or _family_reason(unversioned, GUARDED_FAMILIES)
    if guarded is not None:
        return Denied(path, guarded)
    if _matches(unversioned, "/mcp/server") and any(segment.lower().startswith("oauth") for segment in segments):
        return Denied(path, "OAuth routes never go through the control plane")
    if path in HEALTH_READ_ROUTES or any(_matches(path, prefix) for prefix in MANAGEMENT_PREFIXES):
        return Allowed(path)
    return Denied(path, _family_reason(unversioned, UNMANAGED_FAMILIES) or UNCLASSIFIED)
