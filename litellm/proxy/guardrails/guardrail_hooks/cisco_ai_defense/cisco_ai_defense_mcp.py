"""MCP-specific inspection logic for the Cisco AI Defense guardrail.

The public guardrail class imports this private mixin from
``cisco_ai_defense.py``. Keeping MCP logic here avoids circular imports
while preserving the existing public import path.
"""

import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final, Optional

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_to_applied_guardrails_header,
)
from litellm.types.guardrails import GuardrailEventHooks

if TYPE_CHECKING:
    from litellm.types.mcp import MCPPostCallResponseObject

    from .cisco_ai_defense import _ScanContext


def _serialize_mcp_content_item(item: object) -> dict[str, object]:
    """Serialize an MCP content item to a JSON-friendly dict.

    Handles raw dicts, MCP SDK Pydantic models, and simple ``.text`` objects.
    """
    if isinstance(item, dict):
        return dict(item)
    model_dump: Final = getattr(item, "model_dump", None)
    if callable(model_dump):
        try:
            dumped: Final[dict[str, object]] = model_dump(exclude_none=True, by_alias=True)
            return dict(dumped)
        except TypeError:
            dumped_fallback: Final[dict[str, object]] = model_dump()
            return dict(dumped_fallback)
    text: Final = getattr(item, "text", None)
    if isinstance(text, str):
        return {"type": getattr(item, "type", "text"), "text": text}
    return {"type": "text", "text": str(item)}


def _source_field(source: object, key: str, snake_key: str) -> object:
    if isinstance(source, dict):
        for candidate in (key, snake_key):
            if candidate in source:
                return source[candidate]  # pyright: ignore[reportUnknownVariableType]  # dict-shaped sources arrive untyped
        return None
    return getattr(source, snake_key, None)


class _CiscoAIDefenseMcpMixin:
    """MCP-specific instance methods for ``CiscoAIDefenseGuardrail``.

    Holds the MCP hooks, JSON-RPC payload builders, and redaction helpers.
    """

    if TYPE_CHECKING:
        api_base: str
        inspect_path: str
        inspection_type: str
        _PROVIDER_NAME: str
        guardrail_name: str | None

        @classmethod
        def _mcp_values_only_changed(cls, original: object, sanitized: object) -> bool: ...

        @classmethod
        def _mcp_has_string_change(cls, original: object, sanitized: object) -> bool: ...

        def should_run_guardrail(self, data: dict[str, object], event_type: GuardrailEventHooks) -> bool: ...

        async def _post_inspection(self, url: str, payload: dict[str, object], surface: str) -> object: ...

        def _handle_api_error(
            self,
            error: Exception,
            *,
            request_data: dict[str, object] | None = ...,
            start_time: datetime | None = ...,
            surface: str = ...,
            direction: str = ...,
        ) -> dict[str, object]: ...

        def _finalize_inspection(
            self,
            inspect_response: object,
            request_data: dict[str, object],
            context: "_ScanContext",
            start_time: datetime,
            response_obj: object = ...,
        ) -> object: ...

    # ------------------------------------------------------------------
    # MCP post-tool hook (dispatcher contract)
    # ------------------------------------------------------------------

    async def async_post_mcp_tool_call_hook(
        self,
        kwargs: Mapping[str, object],
        response_obj: "MCPPostCallResponseObject",
        start_time: datetime,
        end_time: datetime,
    ) -> Optional["MCPPostCallResponseObject"]:
        """Scan MCP tool output and return a replacement object on block."""
        del start_time, end_time

        if self.inspection_type != "mcp":
            return None

        request_data: Final[dict[str, object]] = {}
        for key in (
            "name",
            "litellm_call_id",
            "id",
            "user",
            "mcp_tool_name",
            "tool_name",
            "mcp_arguments",
            "arguments",
            "mcp_server_name",
            "server_name",
            "metadata",
            "litellm_metadata",
            "mcp_tool_call_metadata",
            "guardrails",
            MCP_SERVER_GUARDRAILS_KEY,
        ):
            if key in kwargs and kwargs[key] is not None:
                request_data[key] = kwargs[key]
        self._hydrate_mcp_tool_context(request_data)

        if not (
            self.should_run_guardrail(
                data=request_data,
                event_type=GuardrailEventHooks.during_mcp_call,
            )
            or self.should_run_guardrail(
                data=request_data,
                event_type=GuardrailEventHooks.pre_mcp_call,
            )
        ):
            verbose_proxy_logger.debug(
                "Cisco AI Defense guardrail (%s): no MCP mode configured — skipping MCP response scan.",
                self.guardrail_name,
            )
            return None

        original_response: Final = kwargs.get("original_response")
        mcp_tool_response: Final = (
            original_response if original_response is not None else self._extract_mcp_tool_call_response(response_obj)
        )
        if mcp_tool_response is None:
            verbose_proxy_logger.debug("Cisco AI Defense guardrail: no MCP tool response payload to scan, skipping")
            return None

        try:
            await self._inspect_mcp_response(
                request_data=request_data,
                response=mcp_tool_response,
            )
        except HTTPException as exc:
            blocking_response = self._build_blocking_mcp_response(detail=exc.detail, original_response_obj=response_obj)
            self._replace_mcp_tool_response(response_obj, blocking_response)
            if original_response is not None:
                self._replace_mcp_tool_response(original_response, blocking_response)
            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
            verbose_proxy_logger.warning(
                "Cisco AI Defense guardrail (%s): MCP response blocked — "
                "tool output replaced with synthesized violation message.",
                self.guardrail_name,
            )
            return blocking_response

        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
        return None

    def _build_blocking_mcp_response(
        self,
        detail: object,
        original_response_obj: object,
    ) -> "MCPPostCallResponseObject":
        """Build a synthetic MCPPostCallResponseObject for blocked output."""
        import json as _json

        from mcp.types import TextContent

        from litellm.types.llms.base import HiddenParams
        from litellm.types.mcp import MCPPostCallResponseObject

        if isinstance(detail, dict):
            payload = detail
        else:
            payload = {
                "error": "Blocked by Cisco AI Defense Guardrail",
                "message": (str(detail) if detail else "Blocked by Cisco AI Defense Guardrail"),
                "provider": self._PROVIDER_NAME,
                "guardrail": self.guardrail_name,
                "surface": "mcp",
                "direction": "output",
                "action": "block",
            }

        original_hidden: Final = getattr(original_response_obj, "hidden_params", None)
        if isinstance(original_hidden, HiddenParams):
            hidden_params: HiddenParams = original_hidden
        else:
            response_cost: Final[float | None] = getattr(original_hidden, "response_cost", None)
            hidden_params = HiddenParams(response_cost=response_cost) if response_cost is not None else HiddenParams()

        return MCPPostCallResponseObject(
            mcp_tool_call_response=[TextContent(type="text", text=_json.dumps(payload))],
            hidden_params=hidden_params,
        )

    @staticmethod
    def _replace_mcp_tool_response(response_obj: object, replacement_obj: object) -> bool:
        replacement: Final[list[object] | None] = getattr(replacement_obj, "mcp_tool_call_response", None)
        if replacement is None:
            return False

        inner: Final[object | None] = getattr(response_obj, "mcp_tool_call_response", None)
        if inner is not None:
            if CiscoAIDefenseMcpMixin._replace_mcp_tool_response(inner, replacement_obj):
                return True
            try:
                setattr(response_obj, "mcp_tool_call_response", replacement)
                return True
            except (AttributeError, TypeError, ValueError):
                return False

        content: Final = getattr(response_obj, "content", None)
        if isinstance(content, list):
            content[:] = replacement
            structured_replacement: Final = CiscoAIDefenseMcpMixin._replacement_structured_content(replacement)
            if hasattr(response_obj, "structured_content"):
                try:
                    setattr(response_obj, "structured_content", structured_replacement)
                except (AttributeError, TypeError, ValueError):
                    pass
            if hasattr(response_obj, "is_error"):
                try:
                    setattr(response_obj, "is_error", True)
                except (AttributeError, TypeError, ValueError):
                    pass
            return True

        if isinstance(response_obj, list):
            response_obj[:] = replacement
            return True

        if is_str_keyed_dict(response_obj):
            result: Final = response_obj.get("result")
            if isinstance(result, dict):
                result["content"] = replacement
                result["structuredContent"] = CiscoAIDefenseMcpMixin._replacement_structured_content(replacement)
                result["isError"] = True
                return True
            response_obj["result"] = {
                "content": replacement,
                "structuredContent": CiscoAIDefenseMcpMixin._replacement_structured_content(replacement),
                "isError": True,
            }
            return True

        return False

    @staticmethod
    def _replacement_structured_content(
        replacement: object,
    ) -> dict[str, str] | None:
        if not isinstance(replacement, list) or not replacement:
            return None
        first: Final = replacement[0]
        text: Final = first.get("text") if isinstance(first, dict) else getattr(first, "text", None)
        return {"result": text} if isinstance(text, str) else None

    @staticmethod
    def _extract_mcp_tool_call_response(response_obj: object) -> object:
        """Pull the raw tool-call response off a MCPPostCallResponseObject."""
        inner = getattr(response_obj, "mcp_tool_call_response", None)
        if inner is None and isinstance(response_obj, dict):
            inner = response_obj.get("mcp_tool_call_response")
        return inner if inner is not None else response_obj

    # ------------------------------------------------------------------
    # MCP request / response inspection
    # ------------------------------------------------------------------

    async def _inspect_mcp_request(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> object:
        del user_api_key_dict  # carried via logging metadata, not the wire payload
        url: Final = f"{self.api_base}{self.inspect_path}"
        payload: Final = self._build_mcp_request_payload(data=data)
        if payload is None:
            verbose_proxy_logger.debug("Cisco AI Defense guardrail: could not build MCP request payload, skipping")
            return {}
        start_time: Final = datetime.now()
        try:
            inspect_response: Final = await self._post_inspection(url=url, payload=payload, surface="mcp")
        except HTTPException:
            raise
        except Exception as exc:
            return self._handle_api_error(
                exc,
                request_data=data,
                start_time=start_time,
                surface="mcp",
                direction="input",
            )

        from .cisco_ai_defense import _ScanContext

        return self._finalize_inspection(
            inspect_response=inspect_response,
            request_data=data,
            context=_ScanContext(surface="mcp", direction="input"),
            start_time=start_time,
        )

    async def _inspect_mcp_response(
        self,
        request_data: dict[str, object],
        response: object,
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> object:
        del user_api_key_dict  # carried via logging metadata, not the wire payload
        url: Final = f"{self.api_base}{self.inspect_path}"
        payload: Final = self._build_mcp_response_payload(
            request_data=request_data,
            response=response,
        )
        if payload is None:
            verbose_proxy_logger.debug("Cisco AI Defense guardrail: could not build MCP response payload, skipping")
            return {}
        start_time: Final = datetime.now()
        try:
            inspect_response: Final = await self._post_inspection(url=url, payload=payload, surface="mcp")
        except HTTPException:
            raise
        except Exception as exc:
            return self._handle_api_error(
                exc,
                request_data=request_data,
                start_time=start_time,
                surface="mcp",
                direction="output",
            )

        from .cisco_ai_defense import _ScanContext

        return self._finalize_inspection(
            inspect_response=inspect_response,
            request_data=request_data,
            context=_ScanContext(surface="mcp", direction="output"),
            start_time=start_time,
            response_obj=response,
        )

    def _build_mcp_request_payload(
        self,
        data: Mapping[str, object],
    ) -> dict[str, object] | None:
        """Build the JSON-RPC ``tools/call`` envelope sent to ``/inspect/mcp``.

        The Cisco AI Defense MCP inspect endpoint expects the JSON-RPC
        envelope itself as the request body — *not* wrapped under a
        ``request`` key with sibling ``metadata`` / ``config`` keys. Policies
        are applied based on the API key linked to the request. Operator
        metadata (user, call id, src/dst app, etc.) is carried out-of-band
        via the standard logging payload so the wire contract stays
        identical to a hand-rolled ``curl`` against ``/inspect/mcp``.
        """
        if data.get("jsonrpc") == "2.0":
            return {
                "jsonrpc": "2.0",
                "id": (data.get("id") or data.get("litellm_call_id") or "litellm-mcp"),
                "method": data.get("method") or "tools/call",
                "params": data.get("params") or {},
            }

        tool_name: Final = data.get("mcp_tool_name") or data.get("tool_name") or data.get("name")
        if not tool_name:
            return None

        arguments = data.get("mcp_arguments")
        if arguments is None:
            arguments = data.get("arguments")

        return {
            "jsonrpc": "2.0",
            "id": data.get("litellm_call_id") or "litellm-mcp",
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": (arguments if isinstance(arguments, dict) else {}),
            },
        }

    def _build_mcp_response_payload(
        self,
        request_data: Mapping[str, object],
        response: object,
    ) -> dict[str, object] | None:
        """Build the MCP response-inspection body sent to ``/inspect/mcp``."""
        request_payload: Final = self._build_mcp_request_payload(data=request_data)
        if request_payload is None:
            return None
        normalized: Final = self._normalize_mcp_response(response)
        if normalized is None:
            return None

        payload: Final = dict(request_payload)
        response_id: Final = normalized.get("id")
        if response_id not in (None, "litellm-mcp"):
            payload["id"] = response_id
        elif payload.get("id") in (None, "litellm-mcp"):
            request_id: Final = request_data.get("litellm_call_id") or request_data.get("id")
            if request_id:
                payload["id"] = request_id

        if "result" in normalized:
            payload["result"] = normalized["result"]
        if "error" in normalized:
            payload["error"] = normalized["error"]
        return payload

    def _redact_mcp_tool_response(
        self,
        request_data: Mapping[str, object],
        response_obj: object,
        sanitized_payload: Mapping[str, object] | None,
    ) -> bool:
        """Apply MCP response masks only when the inspected JSON-RPC shape is intact."""
        if sanitized_payload is None:
            return False
        original_payload: Final = self._build_mcp_response_payload(request_data, response_obj)
        if original_payload is None or not self._mcp_response_payload_is_aligned(original_payload, sanitized_payload):
            return False

        for section in ("result", "error"):
            if section not in sanitized_payload:
                continue
            if self._apply_mcp_response_section(response_obj, section, sanitized_payload[section]):
                return True
        return False

    @classmethod
    def _mcp_response_payload_is_aligned(
        cls,
        original: Mapping[str, object],
        sanitized: Mapping[str, object],
    ) -> bool:
        """Require stable JSON-RPC structure and allow only string-value rewrites."""
        if original.keys() != sanitized.keys():
            return False
        if any(original.get(key) != sanitized.get(key) for key in ("jsonrpc", "id", "method")):
            return False
        if "params" in original and not cls._mcp_values_only_changed(original["params"], sanitized["params"]):
            return False
        sections: Final = tuple(key for key in ("result", "error") if key in original)
        return bool(sections) and all(
            cls._mcp_values_only_changed(original[key], sanitized[key])
            and cls._mcp_has_string_change(original[key], sanitized[key])
            for key in sections
        )

    @classmethod
    def _apply_mcp_response_section(cls, response_obj: object, section: str, sanitized: object) -> bool:
        """Rewrite only the result/error content while retaining the response wrapper."""
        if is_str_keyed_dict(response_obj):
            if section in response_obj:
                response_obj[section] = sanitized  # rebind-ok: the MCP dispatcher returns the same response object
                return True
            if section != "result" or not is_str_keyed_dict(sanitized):
                return False
            if not cls._apply_mcp_content(response_obj.get("content"), sanitized.get("content")):
                return False
            structured: Final = sanitized.get("structuredContent", sanitized.get("structured_content"))
            return structured is None or cls._apply_mcp_structured_content(response_obj, structured)

        inner: Final[object] = getattr(response_obj, "mcp_tool_call_response", None)
        if inner is not None:
            return cls._apply_mcp_response_section(inner, section, sanitized)
        if section == "error" or not is_str_keyed_dict(sanitized):
            return False

        content: Final = sanitized.get("content")
        if content is not None and not cls._apply_mcp_content(cls._coerce_to_content_list(response_obj), content):
            return False
        structured_content: Final = sanitized.get("structuredContent", sanitized.get("structured_content"))
        if structured_content is not None:
            return cls._apply_mcp_structured_content(response_obj, structured_content)
        return content is not None

    @classmethod
    def _apply_mcp_content(cls, original: object, sanitized: object) -> bool:
        original_items: Final = as_object_list(original)
        items: Final = as_object_list(sanitized)
        if original_items is None or items is None or len(original_items) != len(items):
            return False
        return all(
            is_str_keyed_dict(item) and cls._apply_mcp_content_item(original_item, item)
            for original_item, item in zip(original_items, items)
        )

    @staticmethod
    def _apply_mcp_structured_content(response: object, structured: object) -> bool:
        if is_str_keyed_dict(response):
            key: Final = "structured_content" if "structured_content" in response else "structuredContent"
            if key not in response:
                return False
            response[key] = structured  # rebind-ok: the MCP dispatcher returns the same response object
            return True
        if isinstance(response, list):
            items: Final[list[object]] = response
            pairs: Final = tuple(
                (item[0], item[1])
                for item in items
                if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            )
            if len(pairs) == len(items):
                for index, (name, _) in enumerate(pairs):
                    if name in ("structuredContent", "structured_content"):
                        items[index] = (name, structured)
                        return True
                return False
        attr: Final = "structured_content"
        if not hasattr(response, attr):
            return False
        try:
            setattr(response, attr, structured)
        except (AttributeError, TypeError, ValueError):
            return False
        return True

    @staticmethod
    def _apply_mcp_content_item(original: object, sanitized: Mapping[str, object]) -> bool:
        """Copy sanitized fields into an existing MCP content item without changing its type."""
        if is_str_keyed_dict(original):
            if original.keys() != sanitized.keys():
                return False
            original.update(sanitized)
            return True
        if isinstance(original, tuple):
            return False
        model_dump: Final[object] = getattr(original, "model_dump", None)
        if callable(model_dump):
            try:
                original_fields = model_dump(exclude_none=True, by_alias=True)
            except TypeError:
                original_fields = model_dump()
            if not is_str_keyed_dict(original_fields) or original_fields.keys() != sanitized.keys():
                return False
        elif any(getattr(original, key, None) is None for key in sanitized):
            return False
        for key, value in sanitized.items():
            if getattr(original, key, None) == value:
                continue
            attr = key
            if not hasattr(original, attr):
                parts = key.split("_")
                attr = parts[0] + "".join(part.title() for part in parts[1:])
            if not hasattr(original, attr):
                # MCP SDK models commonly use snake_case for camelCase wire fields.
                attr = "".join(("_" + ch.lower()) if ch.isupper() else ch for ch in key)
            if not hasattr(original, attr):
                return False
            try:
                setattr(original, attr, value)
            except (AttributeError, TypeError, ValueError):
                return False
        return True

    @staticmethod
    def _hydrate_mcp_tool_context(request_data: dict[str, object]) -> None:
        metadata = request_data.get("mcp_tool_call_metadata")
        if metadata is None:
            nested: Final = request_data.get("metadata") or request_data.get("litellm_metadata")
            if isinstance(nested, dict):
                metadata = nested.get("mcp_tool_call_metadata")
        if not isinstance(metadata, dict):
            return

        name: Final = metadata.get("name")
        arguments: Final = metadata.get("arguments")
        server_name: Final = metadata.get("mcp_server_name")

        if name:
            request_data.setdefault("mcp_tool_name", name)
            request_data.setdefault("tool_name", name)
            request_data.setdefault("name", name)
        if arguments is not None:
            request_data.setdefault("mcp_arguments", arguments)
            request_data.setdefault("arguments", arguments)
        if server_name:
            request_data.setdefault("mcp_server_name", server_name)
            request_data.setdefault("server_name", server_name)

    @staticmethod
    def _normalize_mcp_response(response: object) -> dict[str, object] | None:
        """Normalize an MCP tool response into a JSON-RPC envelope.

        Handles JSON-RPC dicts, raw content lists, MCP SDK models, and
        Pydantic-coerced ``[(field_name, value)]`` lists.
        """
        wrapper_content: Final[object] = getattr(response, "mcp_tool_call_response", None)
        inner: Final = (
            response.get("mcp_tool_call_response")
            if wrapper_content is None and is_str_keyed_dict(response)
            else wrapper_content
        )
        if inner is not None:
            return CiscoAIDefenseMcpMixin._normalize_mcp_response(inner)
        if is_str_keyed_dict(response):
            if response.get("jsonrpc") == "2.0":
                return dict(response)
            if isinstance(response.get("result"), dict):
                return {
                    "jsonrpc": "2.0",
                    "id": response.get("id") or "litellm-mcp",
                    "result": response["result"],
                }
            content = response.get("content")
            if isinstance(content, list):
                return {
                    "jsonrpc": "2.0",
                    "id": response.get("id") or "litellm-mcp",
                    "result": CiscoAIDefenseMcpMixin._build_mcp_result(content=content, source=response),
                }
        if isinstance(response, list):
            if response and all(
                isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in response
            ):
                response_fields: Final = dict(response)
                inner_content: Final = response_fields.get("content")
                if isinstance(inner_content, list):
                    return {
                        "jsonrpc": "2.0",
                        "id": "litellm-mcp",
                        "result": CiscoAIDefenseMcpMixin._build_mcp_result(
                            content=inner_content, source=response_fields
                        ),
                    }
                else:
                    return None
            return {
                "jsonrpc": "2.0",
                "id": "litellm-mcp",
                "result": CiscoAIDefenseMcpMixin._build_mcp_result(content=response),
            }
        model_dump: Final = getattr(response, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump(exclude_none=True, by_alias=True)
            except TypeError:
                dumped = model_dump()
            if isinstance(dumped, dict):
                return CiscoAIDefenseMcpMixin._normalize_mcp_response(dumped)
        content = getattr(response, "content", None)
        if isinstance(content, list):
            return {
                "jsonrpc": "2.0",
                "id": "litellm-mcp",
                "result": CiscoAIDefenseMcpMixin._build_mcp_result(content=content, source=response),
            }
        return None

    @staticmethod
    def _build_mcp_result(
        content: Sequence[object],
        source: object = None,
    ) -> dict[str, object]:
        result: Final[dict[str, object]] = {"content": [_serialize_mcp_content_item(item) for item in content]}
        for key, snake_key in (("structuredContent", "structured_content"), ("isError", "is_error")):
            value = _source_field(source, key, snake_key)
            if value is not None and (key != "isError" or isinstance(value, bool)):
                result[key] = value
        return result

    # ------------------------------------------------------------------
    # MCP redact (in-place rewrite of tool output)
    # ------------------------------------------------------------------

    @staticmethod
    def _set_mcp_tool_response_text(response_obj: object, text: str) -> bool:
        """Replace text content in any supported MCP response shape."""
        if response_obj is None:
            return False

        inner: Final[object | None] = getattr(response_obj, "mcp_tool_call_response", None)
        if inner is not None:
            return CiscoAIDefenseMcpMixin._set_mcp_tool_response_text(inner, text)

        content_list: Final = CiscoAIDefenseMcpMixin._coerce_to_content_list(response_obj)

        replaced = False
        if isinstance(content_list, list):
            for item in content_list:
                if isinstance(item, dict) and item.get("type") == "text":
                    item["text"] = text
                    replaced = True
                elif hasattr(item, "type") and getattr(item, "type", None) == "text":
                    try:
                        setattr(item, "text", text)
                        replaced = True
                    except (AttributeError, TypeError, ValueError):
                        continue

        replacement: Final = {"result": text}
        if (
            isinstance(response_obj, list)
            and response_obj
            and all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in response_obj)
        ):
            for index, item in enumerate(response_obj):
                if item[0] in ("structuredContent", "structured_content"):
                    response_obj[index] = (item[0], replacement)
                    replaced = True
        elif hasattr(response_obj, "structured_content"):
            try:
                setattr(response_obj, "structured_content", replacement)
                replaced = True
            except (AttributeError, TypeError, ValueError):
                pass
        elif isinstance(response_obj, dict):
            result: Final = response_obj.get("result")
            target: Final[dict[object, object]] = result if isinstance(result, dict) else response_obj
            structured_key: Final = "structured_content" if "structured_content" in target else "structuredContent"
            if structured_key in target:
                target[structured_key] = replacement
                replaced = True

        return replaced

    @staticmethod
    def _coerce_to_content_list(response_obj: object) -> Sequence[object] | None:
        """Find the MCP content list inside supported response shapes."""
        if response_obj is None:
            return None
        inner: Final[object | None] = getattr(response_obj, "mcp_tool_call_response", None)
        if inner is not None:
            return CiscoAIDefenseMcpMixin._coerce_to_content_list(inner)
        if is_str_keyed_dict(response_obj):
            result: Final = response_obj.get("result")
            if is_str_keyed_dict(result):
                result_content: Final = as_object_list(result.get("content"))
                if result_content is not None:
                    return result_content
            content_value: Final = as_object_list(response_obj.get("content"))
            if content_value is not None:
                return content_value
        content: Final = getattr(response_obj, "content", None)
        if isinstance(content, list):
            return content
        if isinstance(response_obj, list):
            if response_obj and all(
                isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in response_obj
            ):
                inner_content: Final = dict(response_obj).get("content")
                if isinstance(inner_content, list):
                    return inner_content
                return None
            return response_obj
        return None

    # ------------------------------------------------------------------
    # MCP-specific verdict extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _mcp_verdict_containers(inspect_response: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
        yield inspect_response
        yield from (
            container
            for container in (inspect_response.get("result"), inspect_response.get("data"))
            if is_str_keyed_dict(container)
        )

    @staticmethod
    def _mcp_redaction_payloads(container: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
        for value in map(
            container.get,
            (
                "sanitized_payload",
                "sanitizedPayload",
                "modified_payload",
                "modifiedPayload",
                "redacted_content",
                "redactedContent",
            ),
        ):
            try:
                payload: object = json.loads(value) if isinstance(value, str) else value
            except (TypeError, ValueError):
                continue
            if is_str_keyed_dict(payload):
                yield payload

    @staticmethod
    def _mcp_arguments_from_params(container: Mapping[str, object]) -> Mapping[str, object] | None:
        params: Final = container.get("params")
        args: Final = params.get("arguments") if is_str_keyed_dict(params) else None
        return args if is_str_keyed_dict(args) and args else None

    @classmethod
    def _extract_sanitized_mcp_arguments(
        cls,
        inspect_response: Mapping[str, object],
    ) -> dict[str, object] | None:
        """Pull sanitized MCP tool arguments from the verdict."""
        for container in cls._mcp_verdict_containers(inspect_response):
            if args := cls._mcp_arguments_from_params(container):
                return dict(args)
            for payload in cls._mcp_redaction_payloads(container):
                if inner_args := cls._mcp_arguments_from_params(payload):
                    return dict(inner_args)
                if is_str_keyed_dict(direct := payload.get("arguments")) and direct:
                    return dict(direct)
        return None

    @classmethod
    def _extract_sanitized_mcp_payload(
        cls,
        inspect_response: Mapping[str, object],
    ) -> Mapping[str, object] | None:
        """Extract the full masked MCP JSON-RPC payload returned by AI Defense."""
        for container in cls._mcp_verdict_containers(inspect_response):
            for payload in cls._mcp_redaction_payloads(container):
                if payload.get("jsonrpc") == "2.0":
                    return payload
        return None


CiscoAIDefenseMcpMixin = _CiscoAIDefenseMcpMixin
