from typing import Final, List, Optional, Union

from litellm.types.guardrails import GuardrailEventHooks, Mode


class EnterpriseCustomGuardrailHelper:
    @staticmethod
    def _should_run_if_mode_by_tag(
        data: dict,
        event_hook: Optional[
            Union[GuardrailEventHooks, List[GuardrailEventHooks], Mode]
        ],
        event_type: Optional[GuardrailEventHooks] = None,
    ) -> Optional[bool]:
        """
        Returns True if the guardrail should be run for this request and event_type.

        Logic:
        - If a request tag matches a Mode tag key, only run if event_type matches
          the tag's value (the mode for that tag).
        - A logging_only event the matched tag's mode does not list falls back to
          default mode(s), so a tag never removes the default logging scan.
        - If no request tag matches, fall back to default mode(s).
        """
        from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
        from litellm.litellm_core_utils.call_kwargs import optional_str
        from litellm.litellm_core_utils.core_helpers import (
            as_str_mapping,
            get_metadata_variable_name_from_kwargs,
        )
        from litellm.litellm_core_utils.litellm_logging import (
            StandardLoggingPayloadSetup,
        )
        from litellm.router_strategy.tag_based_routing import (
            without_baggage_mapped_tags,
        )
        from litellm.proxy._types import CommonProxyErrors
        from litellm.proxy.proxy_server import premium_user

        if not premium_user:
            raise Exception(
                f"Setting tag based guardrail modes is only available in litellm-enterprise. {CommonProxyErrors.not_premium_user.value}."
            )

        if event_hook is None or not isinstance(event_hook, Mode):
            return None

        payload: Final[dict[str, object]] = data
        logged_params: Final = payload.get("litellm_params")
        tag_source, stamp_source, other_stamp_source = (
            (logged_params, logged_params.get("metadata"), logged_params.get("litellm_metadata"))
            if event_type is GuardrailEventHooks.logging_only and is_str_keyed_dict(logged_params)
            else (payload, payload.get(get_metadata_variable_name_from_kwargs(payload)), None)
        )
        proxy_server_request: Final = as_str_mapping(tag_source.get("proxy_server_request")) or {}

        request_tags = without_baggage_mapped_tags(
            without_baggage_mapped_tags(
                StandardLoggingPayloadSetup.get_request_tags(
                    litellm_params=tag_source,
                    proxy_server_request=proxy_server_request,
                ),
                stamp_source,
                keep_serving_deployment_tags=True,
            ),
            other_stamp_source,
            keep_serving_deployment_tags=True,
        )

        # Check if any request tag matches a Mode tag key
        matched_mode = None
        if request_tags:
            for tag in request_tags:
                if event_type is GuardrailEventHooks.logging_only and optional_str(tag) is None:
                    continue
                if tag in event_hook.tags:
                    matched_mode = event_hook.tags[tag]
                    break

        tag_modes: Final = matched_mode if isinstance(matched_mode, list) else [matched_mode]
        tag_decides: Final = event_type is not GuardrailEventHooks.logging_only or event_type.value in tag_modes
        if matched_mode is not None and tag_decides:
            # Tag matched: only run if event_type matches the tag's mode value(s)
            if event_type is not None:
                if isinstance(matched_mode, list):
                    return event_type.value in matched_mode
                return event_type.value == matched_mode
            return True

        # No tag decided: fall back to default mode(s)
        if event_hook.default is not None:
            if event_type is not None:
                default_list = (
                    event_hook.default
                    if isinstance(event_hook.default, list)
                    else [event_hook.default]
                )
                return event_type.value in default_list
            return False

        return False
