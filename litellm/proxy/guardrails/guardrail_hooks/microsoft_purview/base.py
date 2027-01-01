import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    decoded_json_object,
    int_of,
    iter_items,
    json_contains,
    require_get,
    subscript,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    convert_content_list_to_str,
    extract_search_results_text,
)
from litellm.litellm_core_utils.url_utils import encode_url_path_segment
from litellm.llms.anthropic.common_utils import tool_calls_with_server_tool_calls
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import AllMessageValues

GRAPH_API_BASE: Final = "https://graph.microsoft.com/v1.0"
TOKEN_ENDPOINT_TEMPLATE: Final = "https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"
GRAPH_SCOPE: Final = "https://graph.microsoft.com/.default"

# Protection scope cache TTL in seconds (1 hour, per Microsoft recommendation).
SCOPE_CACHE_TTL_SECONDS: Final = 3600.0

_DECODED_JSON: Final = TypeAdapter(object)
_OBJECT_TUPLE: Final = TypeAdapter(tuple[object, ...])


def _policy_action_blocks(action: object) -> bool:
    policy_action: Final = decoded_json_object(action)
    odata_type: Final = policy_action.get("@odata.type", "")
    action_field: Final = policy_action.get("action", "")

    if json_contains(odata_type, "restrictAccessAction") or action_field == "restrictAccess":
        restriction: Final = policy_action.get("restrictionAction", "")
        return restriction == "block"
    return False


class PurviewGuardrailBase:
    """
    Base class for Microsoft Purview guardrails.

    Manages OAuth2 client-credentials token acquisition, protection scope
    computation with ETag caching, and authenticated POST calls to the
    Microsoft Graph API.
    """

    def __init__(
        self,
        tenant_id: str,
        client_id: str,
        client_secret: str,
        purview_app_name: str = "LiteLLM",
        user_id_field: str = "user_id",
        **kwargs: object,
    ) -> None:
        # Forward remaining kwargs to the next class in the MRO
        # (typically CustomGuardrail).
        super().__init__(**kwargs)

        self.timeout: float | httpx.Timeout | None
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        self.tenant_id = tenant_id
        self.client_id = client_id
        self.client_secret = client_secret
        self.purview_app_name = purview_app_name
        self.user_id_field = user_id_field

        # Token cache: (access_token, expires_at_epoch)
        self._token_cache: tuple[object, float] | None = None

        # Protection scope cache: user_id -> (etag, scope_response, fetched_at)
        # Capped at 1000 entries (LRU eviction) to avoid unbounded growth.
        self._scope_cache: OrderedDict[str, tuple[str, object, float]] = OrderedDict()
        self._scope_cache_maxsize = 1000
        # Use a threading.Lock (not asyncio.Lock) because this lock is acquired
        # from both the proxy's main asyncio event loop and from short-lived
        # event loops created by the logging_hook thread fallback.  In Python
        # 3.10+ an asyncio.Lock is bound to the first event loop that acquires
        # it and raises RuntimeError from any other loop, which would silently
        # break audit logging via the thread fallback.  All critical sections
        # below are pure in-memory dict ops with no awaits, so a synchronous
        # lock is both correct and sufficient.
        self._cache_lock = threading.Lock()

    @staticmethod
    def _encode_graph_user_id(user_id: str) -> str:
        """Percent-encode Entra user id for Graph ``/users/{id}/...`` path segments."""
        return encode_url_path_segment(user_id, field_name="user_id")

    # ------------------------------------------------------------------
    # OAuth2 token management
    # ------------------------------------------------------------------

    async def _get_access_token(self) -> object:
        """Acquire or return cached OAuth2 token via client_credentials grant."""
        now: Final = time.time()
        with self._cache_lock:
            if self._token_cache and self._token_cache[1] > now + 60:
                return self._token_cache[0]

        url: Final = TOKEN_ENDPOINT_TEMPLATE.format(tenant_id=self.tenant_id)
        data: Final = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "scope": GRAPH_SCOPE,
        }
        response: Final = await self.async_handler.post(
            url=url,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        token_data: Final = _DECODED_JSON.validate_python(response.json())
        access_token: Final = subscript(token_data, "access_token")
        expires_in: Final = int_of(require_get(token_data).get("expires_in", 3599))
        # Recompute ``now`` after the await so the expiry reflects when the
        # token was actually received, not when the request started.
        with self._cache_lock:
            self._token_cache = (access_token, time.time() + expires_in)
        verbose_proxy_logger.debug("Purview: acquired new OAuth2 token (expires_in=%ds)", expires_in)
        return access_token

    # ------------------------------------------------------------------
    # Graph API helpers
    # ------------------------------------------------------------------

    async def _graph_post(
        self,
        url: str,
        json_body: dict[str, object],
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[object, dict[str, str]]:
        """POST to Graph API with bearer auth.

        Returns:
            Tuple of (response_json, response_headers).
        """
        token: Final = await self._get_access_token()
        headers: Final = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        verbose_proxy_logger.debug("Purview Graph POST %s", url)
        response: Final = await self.async_handler.post(url=url, headers=headers, json=json_body, timeout=self.timeout)
        response.raise_for_status()
        response_json: Final = _DECODED_JSON.validate_python(response.json())
        response_headers: Final = dict(response.headers)
        verbose_proxy_logger.debug("Purview Graph response: %s", response_json)
        return response_json, response_headers

    # ------------------------------------------------------------------
    # Protection scopes
    # ------------------------------------------------------------------

    async def _compute_protection_scopes(self, user_id: str) -> tuple[str, object]:
        """Call protectionScopes/compute and cache with ETag.

        Returns:
            Tuple of (etag, scope_response).
        """
        encoded_user_id: Final = self._encode_graph_user_id(user_id)
        now: Final = time.time()

        with self._cache_lock:
            cached: Final = self._scope_cache.get(user_id)
            if cached and (now - cached[2]) < SCOPE_CACHE_TTL_SECONDS:
                self._scope_cache.move_to_end(user_id)
                return cached[0], cached[1]

        url: Final = f"{GRAPH_API_BASE}/users/{encoded_user_id}/dataSecurityAndGovernance/protectionScopes/compute"
        body: Final[dict[str, object]] = {
            "activities": "uploadText,downloadText",
            "locations": [
                {
                    "@odata.type": "microsoft.graph.policyLocationApplication",
                    "value": self.client_id,
                }
            ],
        }

        response_json, response_headers = await self._graph_post(url, body)
        etag: Final = response_headers.get("etag", response_headers.get("ETag", ""))

        # Recompute ``now`` after the await so the TTL reflects when the
        # scope response was actually received, not when the request started.
        fetched_at: Final = time.time()
        with self._cache_lock:
            self._scope_cache[user_id] = (etag, response_json, fetched_at)
            # Move refreshed entry to the end so it is treated as most-recently-used.
            # OrderedDict.__setitem__ preserves existing insertion order for known
            # keys, so an explicit move_to_end() call is required.
            self._scope_cache.move_to_end(user_id)
            # Evict least-recently-used entry when cache exceeds max size.
            while len(self._scope_cache) > self._scope_cache_maxsize:
                self._scope_cache.popitem(last=False)
        return etag, response_json

    # ------------------------------------------------------------------
    # Process content
    # ------------------------------------------------------------------

    async def _process_content(
        self,
        user_id: str,
        text: str,
        activity: str,
        etag: str,
        correlation_id: object = None,
    ) -> Mapping[str, object]:
        """Call processContent for DLP policy evaluation.

        Args:
            user_id: Entra object ID of the user.
            text: The content to evaluate.
            activity: ``"uploadText"`` for prompts, ``"downloadText"`` for responses.
            etag: Cached ETag from protectionScopes/compute.
            correlation_id: Optional conversation/thread ID.
        """
        encoded_user_id: Final = self._encode_graph_user_id(user_id)
        url: Final = f"{GRAPH_API_BASE}/users/{encoded_user_id}/dataSecurityAndGovernance/processContent"
        body: Final[dict[str, object]] = {
            "contentToProcess": {
                "contentEntries": [
                    {
                        "@odata.type": "microsoft.graph.processConversationMetadata",
                        "identifier": str(uuid.uuid4()),
                        "content": {
                            "@odata.type": "microsoft.graph.textContent",
                            "data": text,
                        },
                        "name": f"{self.purview_app_name} message",
                        "correlationId": correlation_id or str(uuid.uuid4()),
                        "sequenceNumber": 0,
                        "isTruncated": False,
                    }
                ],
                "activityMetadata": {"activity": activity},
                "deviceMetadata": {},
                "protectedAppMetadata": {
                    "name": self.purview_app_name,
                    "version": "1.0",
                    "applicationLocation": {
                        "@odata.type": "microsoft.graph.policyLocationApplication",
                        "value": self.client_id,
                    },
                },
                "integratedAppMetadata": {
                    "name": self.purview_app_name,
                    "version": "1.0",
                },
            }
        }

        extra_headers: Final[dict[str, str]] = {}
        if etag:
            extra_headers["If-None-Match"] = etag

        response_json, _ = await self._graph_post(url, body, extra_headers)

        # If policies changed, invalidate scope cache so next call re-fetches.
        if require_get(response_json).get("protectionScopeState") == "modified":
            with self._cache_lock:
                self._scope_cache.pop(user_id, None)

        return response_json  # pyright: ignore[reportReturnType]  # main returned the raw Graph JSON

    # ------------------------------------------------------------------
    # User ID resolution
    # ------------------------------------------------------------------

    def _resolve_user_id(self, data: Mapping[str, object], user_api_key_dict: "UserAPIKeyAuth") -> str | None:
        """Resolve the Entra user object ID from request data or auth context.

        Returns the strongest available identity walking down four sources, in
        decreasing trust order:

            1. ``user_api_key_dict.user_id`` — LiteLLM key / JWT-bound user
            2. ``user_api_key_dict.end_user_id`` — request-derived
            3. ``metadata["user_api_key_user_id"]`` — proxy-injected from the key
            4. ``metadata[user_id_field]`` — caller-supplied

        Used only by blocking-mode resolution to disambiguate "no identity at
        all" from "caller supplied an untrusted identity" for the error
        message.  Neither blocking nor audit DLP feeds the untrusted
        fallbacks (2, 4) into Purview itself.
        """
        trusted: Final = self._resolve_trusted_user_id(data, user_api_key_dict)
        if trusted:
            return trusted

        if hasattr(user_api_key_dict, "end_user_id") and user_api_key_dict.end_user_id:
            return str(user_api_key_dict.end_user_id)

        metadata: Final = as_str_mapping(data.get("metadata") or data.get("litellm_metadata") or {})
        if metadata is None:
            return None
        uid = metadata.get("user_api_key_user_id")
        if uid:
            return str(uid)

        uid = metadata.get(self.user_id_field)
        if uid:
            return str(uid)

        return None

    @staticmethod
    def _logging_kwargs_metadata(kwargs: Mapping[str, object]) -> Mapping[str, object]:
        """Metadata dict from ``model_call_details`` / logging kwargs."""
        litellm_params: Final[object] = kwargs.get("litellm_params") or {}
        if not isinstance(litellm_params, dict):
            return {}
        md: Final = litellm_params.get("metadata")
        return md if isinstance(md, dict) else {}

    def _resolve_trusted_user_id(self, data: Mapping[str, object], user_api_key_dict: "UserAPIKeyAuth") -> str | None:
        """Resolve user ID from API-key/JWT-bound identity for blocking DLP.

        Uses only ``UserAPIKeyAuth.user_id`` (bound on the LiteLLM key or JWT).
        Intentionally omits ``UserAPIKeyAuth.end_user_id`` because the proxy sets
        it from caller-controlled request fields (``user``, ``metadata.user_id``,
        ``safety_identifier``, custom headers, etc.) via
        ``get_end_user_id_from_request_body``.

        Also omits ``metadata[user_id_field]`` and
        ``metadata["user_api_key_user_id"]`` for the same impersonation risk when
        the key has no bound user.

        Returns ``None`` when no authenticated identity is available.  Blocking
        hooks must fail closed rather than skip the DLP check.
        """
        if hasattr(user_api_key_dict, "user_id") and user_api_key_dict.user_id:
            return str(user_api_key_dict.user_id)

        return None

    def _resolve_user_id_from_logging_kwargs(self, kwargs: Mapping[str, object]) -> str | None:
        """Trusted-identity-only resolver for logging-only hooks.

        Uses only the proxy-injected ``user_api_key_user_id`` (populated from
        the API-key/JWT-bound ``UserAPIKeyAuth.user_id`` after the proxy
        strips every caller-supplied ``user_api_key_*`` key from the request
        metadata).  Caller-influenceable sources (``user_api_key_end_user_id``,
        ``metadata[user_id_field]``) are not used here so a caller cannot
        cause Purview audit records to be written under a victim's identity.
        Returns ``None`` when no trusted identity is available so the audit
        is skipped rather than misattributed.
        """
        md: Final = self._logging_kwargs_metadata(kwargs)
        uid: Final = md.get("user_api_key_user_id") or kwargs.get("user_api_key_user_id")
        if uid:
            return str(uid)
        return None

    # ------------------------------------------------------------------
    # Policy action evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _should_block(response: Mapping[str, object]) -> bool:
        """Return True if any policyAction requires blocking."""
        for action in iter_items(response.get("policyActions", [])):
            if _policy_action_blocks(action):
                return True
        return False

    # ------------------------------------------------------------------
    # Prompt text for DLP
    # ------------------------------------------------------------------

    @staticmethod
    def is_token_id_prompt(prompt: object) -> bool:
        """Return True if ``prompt`` carries OpenAI completions token ids.

        Covers every list shape that ``completion_prompt_to_str`` cannot decode
        for Purview, including flat ``list[int]`` (single token-id prompt),
        ``list[list[int]]`` (multi-prompt token-id batches), and mixed lists
        that include any token-id sub-array.
        """
        prompt_items: Final = as_object_list(prompt)
        if not prompt_items:
            return False
        for x in prompt_items:
            if isinstance(x, int):
                return True
            if any(isinstance(y, int) for y in as_object_list(x) or ()):
                return True
        return False

    @staticmethod
    def completion_prompt_to_str(prompt: object) -> str | None:
        """Normalize OpenAI ``/v1/completions`` ``prompt`` for text DLP.

        Supports string prompts and list-of-string prompts. List-of-token-id prompts
        are skipped (no plaintext for Purview to evaluate).
        """
        if prompt is None:
            return None
        if isinstance(prompt, str):
            stripped: Final = prompt.strip()
            return stripped or None
        prompt_items: Final = as_object_list(prompt)
        if prompt_items:
            if all(isinstance(x, str) for x in prompt_items):
                joined = "\n".join(s.strip() for s in prompt_items if isinstance(s, str))
                return joined.strip() or None
            if all(isinstance(x, int) for x in prompt_items):
                verbose_proxy_logger.debug("Purview DLP: completions prompt is token ids only; skipping text scan")
                return None
            str_parts: Final = [x for x in prompt_items if isinstance(x, str)]
            if str_parts:
                joined = "\n".join(s.strip() for s in str_parts)
                return joined.strip() or None
        return None

    @staticmethod
    def _extract_tool_call_args_from_message(message: object) -> list[str]:
        """Return plaintext arguments strings from tool_calls and function_call fields.

        Covers both the request path (assistant messages in chat histories that
        carry tool_calls / function_call) and the response path (model-generated
        tool calls returned in a ModelResponse).  Both dict-style and object-style
        representations are handled.
        """
        args: Final[list[str]] = []

        # tool_calls: [{"function": {"arguments": "..."}}]
        tool_calls: Final = tool_calls_with_server_tool_calls(message)
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function") if isinstance(tc, dict) else attribute_or_none(tc, "function")
                if fn is None:
                    continue
                arguments = fn.get("arguments") if isinstance(fn, dict) else attribute_or_none(fn, "arguments")
                if isinstance(arguments, str) and arguments.strip():
                    args.append(arguments)

        # Legacy function_call: {"arguments": "..."}
        function_call: Final = (
            message.get("function_call") if isinstance(message, dict) else getattr(message, "function_call", None)
        )
        if function_call is not None:
            arguments = (
                function_call.get("arguments")
                if isinstance(function_call, dict)
                else getattr(function_call, "arguments", None)
            )
            if isinstance(arguments, str) and arguments.strip():
                args.append(arguments)

        return args

    @staticmethod
    def _sequence_items(value: object) -> tuple[object, ...]:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return _OBJECT_TUPLE.validate_python(value)
        return ()

    @staticmethod
    def _content_texts_for_dlp(message: "AllMessageValues") -> tuple[str, ...]:
        fields: Final = as_str_mapping(message)
        parts: Final = None if fields is None else as_object_list(fields.get("content"))
        if fields is None or parts is None:
            whole: Final = convert_content_list_to_str(message=message).strip()
            return (whole,) if whole else ()
        part_texts: Final = tuple(block.get("text") for part in parts if (block := as_str_mapping(part)) is not None)
        search_text: Final = extract_search_results_text(fields.get("search_results"))
        return tuple(text.strip() for text in (*part_texts, search_text) if isinstance(text, str) and text.strip())

    @classmethod
    def _extract_reasoning_text_from_message(cls, message: object) -> tuple[str, ...]:
        msg_map: Final = as_str_mapping(message)
        if msg_map is None:
            return ()
        reasoning_content: Final = msg_map.get("reasoning_content")
        reasoning_texts: Final = (
            (reasoning_content.strip(),) if isinstance(reasoning_content, str) and reasoning_content.strip() else ()
        )
        thinking_blocks: Final = (
            *cls._sequence_items(msg_map.get("thinking_blocks")),
            *cls._sequence_items(msg_map.get("content")),
        )
        block_texts: Final = tuple(
            thinking.strip()
            for item in thinking_blocks
            if (block := as_str_mapping(item)) is not None
            and block.get("type") == "thinking"
            and isinstance(thinking := block.get("thinking"), str)
            and thinking.strip()
        )
        return (*reasoning_texts, *block_texts)

    def get_prompt_text_for_dlp(self, messages: list["AllMessageValues"]) -> str | None:
        """Concatenate text from every chat message (all roles) for pre-call DLP.

        Evaluates the same payload the model receives, not only the trailing user
        turn.  Each message is separated by ``\\n\\n`` so that tokens at message
        boundaries are not merged (e.g., ``"end of msg1\\n\\nstart of msg2"``
        rather than ``"end of msg1start of msg2"``), which preserves DLP pattern
        detection accuracy across message boundaries.

        Tool-call arguments (``tool_calls[].function.arguments`` and
        ``function_call.arguments``) and replayable reasoning fields
        (``reasoning_content`` and ``thinking_blocks``) are included alongside
        message content so that sensitive data hidden in them is not bypassed.
        """
        if not messages:
            return None
        parts: Final[list[str]] = []
        for msg in messages:
            segments: list[str] = []
            segments.extend(self._content_texts_for_dlp(msg))
            segments.extend(self._extract_reasoning_text_from_message(msg))
            segments.extend(self._extract_tool_call_args_from_message(msg))
            combined = "\n".join(segments)
            if combined.strip():
                parts.append(combined.strip())
        text: Final = "\n\n".join(parts)
        return text or None
