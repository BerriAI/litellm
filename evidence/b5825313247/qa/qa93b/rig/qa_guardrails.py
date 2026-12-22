"""Operator guardrails for the qa93b rig: each writes its decision into spend_logs_metadata."""
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header


def _slm(data):
    bucket = data.setdefault("litellm_metadata" if "litellm_metadata" in data else "metadata", {})
    values = bucket.get("spend_logs_metadata")
    if not isinstance(values, dict):
        values = {}
        bucket["spend_logs_metadata"] = values
    return values


def _text(data):
    parts = []
    for message in data.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(p.get("text", "")) for p in content if isinstance(p, dict))
    for field in ("input", "query", "prompt"):
        if data.get(field) is not None:
            parts.append(str(data.get(field)))
    return " ".join(parts)


class DecisionGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type in ("call_mcp_tool", "list_mcp_tools"):
            return data
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        values = _slm(data)
        blocked = "BLOCKME" in _text(data)
        values["guardrail_decision"] = "block" if blocked else "allow"
        values["guardrail_echo"] = "seen:" + str(values.get("cost_center", ""))
        values["guardrail"] = {"rule": "pii"}
        if blocked:
            raise HTTPException(status_code=400, detail={"error": "blocked by qa-decision"})
        return data


class PostDecisionGuardrail(CustomGuardrail):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        values = _slm(data)
        values["post_decision"] = "post:" + str(values.get("cost_center", ""))
        return response


class StreamEndGuardrail(CustomGuardrail):
    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for chunk in response:
            yield chunk
        values = _slm(request_data)
        values["stream_decision"] = "streamed:" + str(values.get("cost_center", ""))


class McpDecisionGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type != "call_mcp_tool":
            return data
        text = str((data.get("mcp_arguments") or {}).get("text", ""))
        blocked = "BLOCKME" in text
        _slm(data)["guardrail_decision"] = "mcp-block" if blocked else "mcp-allow"
        if blocked:
            raise HTTPException(status_code=400, detail={"error": "blocked by qa-mcp"})
        return data


class McpResultGuardrail(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        texts = [str(text) for text in inputs.get("texts") or []]
        blocked = any("BLOCKRESULT" in text for text in texts)
        _slm(request_data)["post_decision"] = "mcp-result:" + ("blocked" if blocked else "ok")
        if blocked:
            raise HTTPException(status_code=400, detail={"error": "blocked by qa-mcp-result"})
        return inputs
