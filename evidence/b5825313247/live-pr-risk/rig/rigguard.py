"""lpr93b rig guardrails and a probe logger. Loaded from the proxy config directory."""
import json
import os
import time

from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header


def _slm(data):
    """The request's spend_logs_metadata dict, created when absent; None when the caller put a non-dict there."""
    if not isinstance(data, dict):
        return None
    bucket = data.setdefault("litellm_metadata" if "litellm_metadata" in data else "metadata", {})
    if not isinstance(bucket, dict):
        return None
    values = bucket.get("spend_logs_metadata")
    if values is None:
        values = {}
        bucket["spend_logs_metadata"] = values
    return values if isinstance(values, dict) else None


def _tag(values):
    return str(values.get("caller_tag", ""))


class RigPre(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type in ("call_mcp_tool", "list_mcp_tools"):
            return data
        values = _slm(data)
        if values is None:
            return data
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        tag = _tag(values)
        blocked = tag.startswith("block-")
        values["gr_decision"] = ("block:" if blocked else "allow:") + tag
        values["gr_detail"] = {"rule": "pii"}
        values["gr_num"] = 3
        values["gr_flag"] = True
        values["gr_list"] = ["x", "y"]
        if blocked:
            raise HTTPException(status_code=400, detail={"error": "blocked by rig-pre"})
        return data


class RigDuring(CustomGuardrail):
    async def async_moderation_hook(self, data, user_api_key_dict, call_type):
        if call_type in ("call_mcp_tool", "list_mcp_tools"):
            return data
        values = _slm(data)
        if values is not None:
            values["during_decision"] = "during:" + _tag(values)
        return data


class RigPost(CustomGuardrail):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        values = _slm(data)
        if values is None:
            return response
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        tag = _tag(values)
        values["post_decision"] = "logged:" + tag
        if tag.startswith("clear-"):
            values["gr_decision"] = ""
            values.pop("gr_detail", None)
        return response


class RigStreamEnd(CustomGuardrail):
    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for chunk in response:
            yield chunk
        values = _slm(request_data)
        if values is not None:
            values["stream_decision"] = "streamed:" + _tag(values)


class RigMcpPre(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type != "call_mcp_tool":
            return data
        text = str((data.get("mcp_arguments") or {}).get("text", ""))
        values = _slm(data)
        if values is None:
            return data
        blocked = text.startswith("block-")
        values["gr_decision"] = ("block:" if blocked else "allow:") + text
        values["gr_detail"] = {"rule": "mcp"}
        if text.startswith("blank-"):
            values["gr_decision"] = ""
        if blocked:
            raise HTTPException(status_code=400, detail={"error": "blocked by rig-mcp-pre"})
        return data


class RigMcpPost(CustomGuardrail):
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        values = _slm(request_data)
        if values is not None:
            texts = [str(t) for t in inputs.get("texts") or []]
            values["post_mcp_decision"] = "result:" + ("echo" if any("echo:" in t for t in texts) else "other")
        return inputs


class RigProbe(CustomLogger):
    """Records what success/failure callbacks receive, so base and head can be diffed."""

    def _write(self, kind, kwargs):
        path = os.environ.get("RIG_PROBE_OUT")
        if not path:
            return
        slo = kwargs.get("standard_logging_object") or {}
        md = slo.get("metadata") or {}
        lp = kwargs.get("litellm_params") or {}
        lmd = lp.get("metadata") or {}
        row = {
            "ts": time.time(),
            "pid": os.getpid(),
            "kind": kind,
            "call_type": kwargs.get("call_type"),
            "status": slo.get("status"),
            "slm": md.get("spend_logs_metadata"),
            "applied_guardrails": md.get("applied_guardrails"),
            "md_keys": sorted(md.keys()) if isinstance(md, dict) else None,
            "lp_md_slm": lmd.get("spend_logs_metadata") if isinstance(lmd, dict) else None,
            "kw_keys": sorted(k for k in kwargs.keys()),
        }
        with open(path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write("success", kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._write("failure", kwargs)


probe_instance = RigProbe()
