from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail


class DecisionGuardrail(CustomGuardrail):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        bucket = data.setdefault("litellm_metadata" if "litellm_metadata" in data else "metadata", {})
        values = bucket.get("spend_logs_metadata") or {}
        bucket["spend_logs_metadata"] = values
        tag = str(values.get("caller_tag", ""))
        values["gr_decision"] = ("block:" if tag.startswith("block-") else "allow:") + tag
        if tag.startswith("block-"):
            raise HTTPException(status_code=400, detail={"error": "blocked by col-decision"})
        return data
