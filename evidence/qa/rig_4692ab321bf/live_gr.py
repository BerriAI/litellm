from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header


def _values(data):
    bucket = data.setdefault("litellm_metadata" if "litellm_metadata" in data else "metadata", {})
    values = bucket.get("spend_logs_metadata") or {}
    bucket["spend_logs_metadata"] = values
    return values


class DecisionGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        values = _values(data)
        tag = str(values.get("caller_tag", ""))
        blocked = tag.startswith("block-")
        values["gr_decision"] = ("block:" if blocked else "allow:") + tag
        values["gr_detail"] = {"rule": "pii", "score": 0.5}
        values["gr_private"] = "private:" + tag
        if blocked:
            raise HTTPException(status_code=400, detail={"error": "blocked by the decision guardrail"})
        return data


class PostCallDecisionGuardrail(CustomGuardrail):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        add_guardrail_to_applied_guardrails_header(data, self.guardrail_name)
        values = _values(data)
        values["post_decision"] = "passed:" + str(values.get("caller_tag", ""))
        return response
