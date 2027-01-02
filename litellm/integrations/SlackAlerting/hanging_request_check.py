"""
Class to check for LLM API hanging requests


Notes:
- Do not create tasks that sleep, that can saturate the event loop
- Do not store large objects (eg. messages in memory) that can increase RAM usage
"""

import asyncio
import time
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.litellm_logging import mask_api_base_credentials
from litellm.types.integrations.slack_alerting import (
    HANGING_ALERT_BUFFER_TIME_SECONDS,
    MAX_OLDEST_HANGING_REQUESTS_TO_CHECK,
    HangingRequestData,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_REQUEST_STATUS_TARGET: Final = "request_status"

if TYPE_CHECKING:
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
    from litellm.proxy.utils import InternalUsageCache
else:
    SlackAlerting = Any


class AlertingHangingRequestCheck:
    """
    Class to safely handle checking hanging requests alerts
    """

    def __init__(
        self,
        slack_alerting_object: SlackAlerting,
    ):
        self.slack_alerting_object = slack_alerting_object
        # checks run every alerting_threshold / 2 seconds, so entries must
        # stay cached for at least 1.5x the threshold to guarantee a check
        # happens after they cross it
        self.hanging_request_cache_ttl = int(
            self.slack_alerting_object.alerting_threshold * 1.5 + HANGING_ALERT_BUFFER_TIME_SECONDS
        )
        self.hanging_request_cache = InMemoryCache(
            default_ttl=self.hanging_request_cache_ttl,
        )
        self.hanging_tool_call_cache = InMemoryCache(
            default_ttl=self.hanging_request_cache_ttl,
        )

    async def add_request_to_hanging_request_check(
        self,
        request_data: dict | None = None,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        is_tool_call: bool = False,
    ):
        """
        Add a request to the hanging request cache. This is the list of request_ids that gets periodicall checked for hanging requests

        MCP tool calls are kept apart, so many running tool calls never push a stuck LLM request out of the list
        """
        if request_data is None:
            return

        model: Final = request_data.get("model", "")
        api_base: Final = (
            litellm.get_api_base(model=model, optional_params=request_data["deployment"].get("litellm_params", {}))
            if isinstance(request_data.get("deployment", None), dict)
            else None
        )

        hanging_request_data: Final = HangingRequestData(
            request_id=request_data.get("litellm_call_id", ""),
            model=model,
            api_base=api_base,
            key_alias=(user_api_key_dict.key_alias if user_api_key_dict else None) or "",
            team_alias=(user_api_key_dict.team_alias if user_api_key_dict else None) or "",
        )

        tracked_requests: Final = self.hanging_tool_call_cache if is_tool_call else self.hanging_request_cache
        await tracked_requests.async_set_cache(
            key=hanging_request_data.request_id,
            value=hanging_request_data,
            ttl=self.hanging_request_cache_ttl,
        )
        return

    @with_service_target(_REQUEST_STATUS_TARGET)
    async def send_alerts_for_hanging_requests(self):
        """
        Send alerts for hanging requests
        """
        from litellm.proxy.proxy_server import proxy_logging_obj

        #########################################################
        # Find all requests that have been hanging for more than the alerting threshold
        #########################################################
        # check if request_id is in internal usage cache
        if proxy_logging_obj.internal_usage_cache is None:
            return

        await self._send_alerts_for(self.hanging_request_cache, proxy_logging_obj.internal_usage_cache)
        await self._send_alerts_for(self.hanging_tool_call_cache, proxy_logging_obj.internal_usage_cache)

    async def _send_alerts_for(self, cache: InMemoryCache, internal_usage_cache: "InternalUsageCache") -> None:
        hanging_requests: Final = await cache.async_get_oldest_n_keys(
            n=cache.max_size_in_memory,
        )

        for index, request_id in enumerate(hanging_requests):
            if index > 0 and index % MAX_OLDEST_HANGING_REQUESTS_TO_CHECK == 0:
                await asyncio.sleep(0)
            hanging_request_data: HangingRequestData | None = await cache.async_get_cache(
                key=request_id,
            )

            if hanging_request_data is None:
                continue

            if hanging_request_data.alerted:
                continue

            # this means the request status was either success or fail
            # and is not hanging
            if (
                await internal_usage_cache.async_get_cache(
                    key=f"request_status:{hanging_request_data.request_id}",
                    litellm_parent_otel_span=None,
                    local_only=True,
                )
                is not None
            ):
                # clear this request from hanging request cache since the request was either success or failed
                cache._remove_key(
                    key=request_id,
                )
                continue

            request_age_seconds = time.time() - hanging_request_data.created_at
            if request_age_seconds < self.slack_alerting_object.alerting_threshold:
                # in-flight but below the alerting threshold; keep it cached
                # so a later check can alert if it never completes
                continue

            ################
            # Send the Alert on Slack
            ################
            await self.send_hanging_request_alert(hanging_request_data=hanging_request_data)
            # flag so the entry is skipped on later ticks; one alert per hang,
            # with the existing TTL still handling cleanup
            hanging_request_data.alerted = True

    async def check_for_hanging_requests(
        self,
    ):
        """
        Background task that checks all request ids in self.hanging_request_cache to check if they have completed

        Runs every alerting_threshold/2 seconds to check for hanging requests
        """
        while True:
            verbose_proxy_logger.debug("Checking for hanging requests....")
            await self.send_alerts_for_hanging_requests()
            await asyncio.sleep(self.slack_alerting_object.alerting_threshold / 2)

    async def send_hanging_request_alert(
        self,
        hanging_request_data: HangingRequestData,
    ):
        """
        Send a hanging request alert
        """
        from litellm.integrations.SlackAlerting.slack_alerting import AlertType

        ################
        # Send the Alert on Slack
        ################
        sent_api_base: Final = hanging_request_data.api_base
        shown_api_base: Final = None if sent_api_base is None else mask_api_base_credentials(sent_api_base)
        request_info: Final = f"""Request Model: `{hanging_request_data.model}`
API Base: `{shown_api_base}`
Key Alias: `{hanging_request_data.key_alias}`
Team Alias: `{hanging_request_data.team_alias}`"""

        alerting_message = f"`Requests are hanging - {self.slack_alerting_object.alerting_threshold}s+ request time`"
        await self.slack_alerting_object.send_alert(
            message=alerting_message + "\n" + request_info,
            level="Medium",
            alert_type=AlertType.llm_requests_hanging,
            alerting_metadata=hanging_request_data.alerting_metadata or {},
            request_model=hanging_request_data.model,
            api_base=hanging_request_data.api_base,
        )
