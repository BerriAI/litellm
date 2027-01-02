#### What this does ####
#    Class for sending Slack Alerts #
import asyncio
import datetime
import hashlib
import html
import json
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import timedelta
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias
from urllib.parse import urlparse

import httpx
from cachetools import TTLCache
from openai import APIError
from pydantic import TypeAdapter

import litellm
import litellm.litellm_core_utils
import litellm.litellm_core_utils.litellm_logging
import litellm.types
from litellm._internal_context import service_target
from litellm._logging import verbose_logger, verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.constants import (
    HOURS_IN_A_DAY,
    SLACK_DAILY_REPORT_LOCK_ID,
    SLACK_MODEL_DEPRECATION_LOCK_ID,
)
from litellm.cost.shared.model_resolution import base_model_for_pricing
from litellm.integrations.custom_batch_logger import CustomBatchLogger
from litellm.integrations.SlackAlerting.budget_alert_types import (
    get_budget_alert_type,
    get_budget_entity_id,
    uses_dedicated_budget_email,
    uses_generic_budget_email,
)
from litellm.integrations.SlackAlerting.hanging_request_check import (
    AlertingHangingRequestCheck,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    float_of,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.litellm_core_utils.exception_mapping_utils import (
    add_key_name_and_team_to_alert,
)
from litellm.litellm_core_utils.litellm_logging import mask_api_base_credentials
from litellm.litellm_core_utils.secret_redaction import redact_string
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.llms.gemini.empty_image_response import is_answer_without_an_image
from litellm.models.alert import AlertSummaryGroup
from litellm.repositories.config_repository import ConfigRepository
from litellm.repositories.table_repositories import InvitationLinkRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.secret_managers.main import get_secret_bool
from litellm.types.integrations.slack_alerting import *
from litellm.types.integrations.slack_alerting import (
    AgentChangeAlertType,
    AgentChangeEvent,
    AlertType,
    CallInfo,
    InvitationModel,
    Litellm_EntityType,
    VirtualKeyEvent,
    WebhookEvent,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.model_deprecation import (
    DEFAULT_DEPRECATION_CHECK_INTERVAL_SECONDS,
    DEPRECATION_IDLE_POLL_SECONDS,
)

from ..email_alerting import budget_email_recipients, render_budget_email
from ..email_templates.templates import *
from .batching_handler import send_to_webhook, squash_payloads
from .budget_delivery import BudgetDelivery, DeliveryOutcome, DestinationSender, RateLimited, RedisDeliveryLease
from .budget_digest import BudgetDigestQueue
from .budget_email import send_budget_reminder
from .change_alerts import ChangeAlerts
from .ms_teams import (
    MS_TEAMS_ALERT_HEADERS,
    MS_TEAMS_ALERTING_DESTINATION,
    build_ms_teams_payload,
    get_ms_teams_webhook_url,
)
from .utils import process_slack_alerting_variables

if TYPE_CHECKING:
    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router as _Router

    Router = _Router
else:
    Router = Any


_BudgetChatTransport: TypeAlias = Literal["webhook", "ms_teams", "slack"]


def _destination_digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


_SPACED_COMMA_BEFORE_URL: Final = re.compile(r",\s+(?=https?://)")
_COMMA_BEFORE_URL: Final = re.compile(r",(?=https?://)")
_TRAILING_SEPARATORS: Final = ", \t\r\n\f\v"


def _split_before_query(text: str) -> tuple[str, ...]:
    before_query, query_mark, query = text.partition("?")
    parts: Final = tuple(_COMMA_BEFORE_URL.split(before_query))
    return (*parts[:-1], parts[-1] + query_mark + query)


def _split_joined_webhooks(text: str) -> tuple[str, ...]:
    pieces: Final = _SPACED_COMMA_BEFORE_URL.split(text.rstrip(_TRAILING_SEPARATORS))
    return tuple(chain.from_iterable(_split_before_query(piece) for piece in pieces))


def _is_http_url(url: str) -> bool:
    try:
        return urlparse(url).scheme in ("http", "https")
    except ValueError:
        return False


def _usable_webhooks(configured: str | Sequence[str] | None) -> tuple[str, ...]:
    candidates: Final = _split_joined_webhooks(configured) if isinstance(configured, str) else configured or ()
    stripped: Final = (url.strip() for url in candidates)
    return tuple(url for url in stripped if _is_http_url(url))


class _SupportsLookup(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


def _key_shown_in_email(key: str) -> str:
    if get_secret_bool("EMAIL_INCLUDE_API_KEY", default_value=True) is False:
        return "[Key hidden for security - retrieve from dashboard]"
    return key


def _masked_deployment_id(litellm_params: object, api_base: str | None) -> str | None:
    if api_base is None or "://*****@" not in api_base:
        return None
    request_params: Final = as_str_mapping(litellm_params) or {}
    request_metadata: Final = as_str_mapping(request_params.get("metadata")) or as_str_mapping(
        request_params.get("litellm_metadata")
    )
    model_info: Final = as_str_mapping(request_metadata.get("model_info")) if request_metadata else None
    deployment_id: Final = model_info.get("id") if model_info else None
    return deployment_id if isinstance(deployment_id, str) else None


def _proxy_llm_router() -> Router | None:
    from litellm.proxy.proxy_server import llm_router

    return llm_router


def _masked_api_base(api_base: str | None) -> str | None:
    return None if api_base is None else mask_api_base_credentials(api_base)


_DAILY_REPORT_TARGET: Final = "daily_report_schedule"


def _digest_text(
    alert_type: str,
    level: str,
    start: datetime.datetime,
    message: str,
    *,
    end: datetime.datetime | None = None,
    count: int = 1,
) -> str:
    text: Final = (
        f"Alert type: `{alert_type}` (Digest)\nLevel: `{level}`\nStart: `{start:%Y-%m-%d %H:%M:%S}`\n"
        f"End: `{end or start:%Y-%m-%d %H:%M:%S}`\nCount: `{count}`\n\nMessage: {message}"
    )
    url: Final = os.getenv("PROXY_BASE_URL")
    return f"{text}\n\nProxy URL: `{url}`" if url is not None else text


async def _model_deprecations_enabled() -> bool:
    from litellm.proxy.proxy_server import prisma_client

    return prisma_client is None or await ConfigRepository(prisma_client, use_writer=True).model_deprecations_enabled()


class SlackAlerting(CustomBatchLogger):
    """
    Class for sending Slack Alerts
    """

    preserve_events_added_during_flush = True

    # Class variables or attributes
    def __init__(
        self,
        internal_usage_cache: DualCache | None = None,
        alerting_threshold: float | None = None,  # threshold for slow / hanging llm responses (in seconds)
        alerting: list[str] | None = [],
        alert_types: list[AlertType] = DEFAULT_ALERT_TYPES,
        alert_to_webhook_url: dict[AlertType, list[str] | str]
        | None = None,  # if user wants to separate alerts to diff channels
        alerting_args={},
        default_webhook_url: str | None = None,
        model_deprecations_enabled: Callable[[], Awaitable[bool]] = _model_deprecations_enabled,
        alert_type_config: dict[str, dict] | None = None,
        async_http_handler: AsyncHTTPHandler | None = None,
        budget_email_recipient_resolver: Callable[[WebhookEvent], Awaitable[tuple[str, ...]]] = budget_email_recipients,
        budget_recipient_cache_timer: Callable[[], float] = time.monotonic,
        **kwargs,
    ):
        if alerting_threshold is None:
            alerting_threshold = 300
        self.alerting_threshold = alerting_threshold
        self.alerting = alerting
        self.alert_types = alert_types
        self.internal_usage_cache = internal_usage_cache or DualCache()
        self.async_http_handler = async_http_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.LoggingCallback
        )
        self.saved_alert_to_webhook_url = None if alert_to_webhook_url is None else dict(alert_to_webhook_url)
        self.alert_to_webhook_url = process_slack_alerting_variables(
            alert_to_webhook_url=None if alert_to_webhook_url is None else dict(alert_to_webhook_url)
        )
        self.is_running = False
        self.alerting_args = SlackAlertingArgs.model_validate(alerting_args)
        self.default_webhook_url = default_webhook_url
        self.llm_router: Router | None = None
        self.model_deprecations_enabled: Final = model_deprecations_enabled
        self.flush_lock = asyncio.Lock()
        self.periodic_started = False
        self._periodic_flush_task: asyncio.Task[None] | None = None
        self.hanging_request_check = AlertingHangingRequestCheck(
            slack_alerting_object=self,
        )
        self.alert_type_config: dict[str, AlertTypeConfig] = {}
        if alert_type_config:
            for key, val in alert_type_config.items():
                self.alert_type_config[key] = AlertTypeConfig(**val) if isinstance(val, dict) else val
        self.digest_buckets: dict[str, DigestEntry] = {}
        self.digest_lock = asyncio.Lock()
        self._budget_chat_delivery: Final[Mapping[_BudgetChatTransport, BudgetDelivery]] = MappingProxyType(
            {
                "webhook": BudgetDelivery(self.internal_usage_cache),
                "ms_teams": BudgetDelivery(self.internal_usage_cache),
                "slack": BudgetDelivery(self.internal_usage_cache),
            }
        )
        self._budget_email_delivery: Final = BudgetDelivery(self.internal_usage_cache)
        self._budget_email_recipient_resolver: Final = budget_email_recipient_resolver
        self._budget_team_recipient_cache: Final[TTLCache[str, tuple[str, ...]]] = TTLCache(
            maxsize=128, ttl=5, timer=budget_recipient_cache_timer
        )
        self._budget_email_slots: Final = asyncio.Semaphore(4)
        self._budget_email_events: Final[set[str]] = set()  # mutable-ok: coalesce active email work, removed in finally
        super().__init__(**kwargs, flush_lock=self.flush_lock)
        self.log_queue: list[AlertQueueItem]  # mutable-ok: CustomBatchLogger owns and trims this queue
        self._budget_digests: Final = BudgetDigestQueue(self.internal_usage_cache, self._budget_chat_delivery["slack"])
        self.change_alerts: Final = ChangeAlerts(self)

    def _ensure_periodic_flush_task(self) -> None:
        if self.periodic_started and (self._periodic_flush_task is None or not self._periodic_flush_task.done()):
            return
        self._periodic_flush_task = asyncio.create_task(self.periodic_flush())
        self.periodic_started = True

    def update_values(
        self,
        alerting: list[str] | None = None,
        alerting_threshold: float | None = None,
        alert_types: list[AlertType] | None = None,
        alert_to_webhook_url: dict[AlertType, list[str] | str] | None = None,
        alerting_args: dict | None = None,
        llm_router: Router | None = None,
        alert_type_config: dict[str, dict] | None = None,
    ):
        if alerting is not None:
            self.alerting = alerting
            self._ensure_periodic_flush_task()
        if alerting_threshold is not None:
            self.alerting_threshold = alerting_threshold
        if alert_types is not None:
            self.alert_types = alert_types
        if alerting_args is not None:
            self.alerting_args = SlackAlertingArgs.model_validate(alerting_args)
            self._ensure_periodic_flush_task()
        if alert_type_config is not None:
            for key, val in alert_type_config.items():
                self.alert_type_config[key] = AlertTypeConfig(**val) if isinstance(val, dict) else val

        if alert_to_webhook_url is not None:
            self.saved_alert_to_webhook_url = {**(self.saved_alert_to_webhook_url or {}), **alert_to_webhook_url}
            _new_values: Final = process_slack_alerting_variables(alert_to_webhook_url=dict(alert_to_webhook_url)) or {}
            self.alert_to_webhook_url = {**(self.alert_to_webhook_url or {}), **_new_values}
        if llm_router is not None:
            self.llm_router = llm_router

    def _prepare_outage_value_for_cache(
        self, outage_value: Mapping[str, object] | ProviderRegionOutageModel | OutageModel
    ) -> dict[str, object]:
        """
        Helper method to prepare outage value for Redis caching.
        Converts set objects to lists for JSON serialization.
        """
        # Convert to dict for processing
        cache_value: Final = dict(outage_value)

        if "deployment_ids" in cache_value and isinstance(cache_value["deployment_ids"], set):
            cache_value["deployment_ids"] = list(cache_value["deployment_ids"])
        return cache_value

    def _restore_outage_value_from_cache(self, outage_value: dict[str, object] | None) -> dict[str, object] | None:
        """
        Helper method to restore outage value after retrieving from cache.
        Converts list objects back to sets for proper handling.
        """
        if not outage_value:
            return outage_value
        deployment_ids: Final = outage_value.get("deployment_ids")
        if isinstance(deployment_ids, list):
            outage_value["deployment_ids"] = set(deployment_ids)
        return outage_value

    def selected_alert_types(self) -> Sequence[AlertType | AgentChangeAlertType]:
        """The alerts that are on. An admin who never stored a list gets the agent change alerts with the feature."""
        from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled

        if self.alert_types is DEFAULT_ALERT_TYPES and change_requests_enabled():
            return (*self.alert_types, *AgentChangeAlertType)
        return self.alert_types

    def _all_possible_alert_types(self):
        # used by the UI to show all supported alert types
        # Note: This is not the alerts the user has configured, instead it's all possible alert types a user can select
        # return list of all values AlertType enum
        return list(AlertType)

    def _configured_url_behind_mask(
        self, litellm_params: object, api_base: str | None, sent_api_base: str | None
    ) -> str | None:
        if api_base is None or "://*****@" not in api_base:
            return None
        deployment_id: Final = _masked_deployment_id(litellm_params, api_base)
        deployment: Final = (
            self.llm_router.registry().deployment(deployment_id) if self.llm_router and deployment_id else None
        )
        if deployment is None:
            return sent_api_base or deployment_id
        base_url: Final = (as_str_mapping(deployment.litellm_params.model_extra) or {}).get("base_url")
        return deployment.litellm_params.api_base or (base_url if isinstance(base_url, str) else deployment_id)

    def _response_taking_too_long_callback_helper(
        self,
        kwargs: Mapping[str, object],  # kwargs to completion
        start_time: datetime.datetime,
        end_time: datetime.datetime,  # start/end time
    ):
        try:
            time_difference: Final = end_time - start_time
            # Convert the timedelta to float (in seconds)
            time_difference_float: Final = time_difference.total_seconds()
            litellm_params: Final = kwargs.get("litellm_params", {})
            model: Final = str(kwargs.get("model") or "")
            api_base: Final = litellm.get_api_base(model=model, optional_params=litellm_params)
            sent_api_base: Final = (as_str_mapping(kwargs.get("additional_args")) or {}).get("api_base")
            digest_group: Final = self._configured_url_behind_mask(
                litellm_params, api_base, sent_api_base if isinstance(sent_api_base, str) else None
            )
            messages = kwargs.get("messages", None)
            # if messages does not exist fallback to "input"
            if messages is None:
                messages = kwargs.get("input", None)

            # only use first 100 chars for alerting
            _messages: Final = str(messages)[:100]

            return time_difference_float, model, api_base, digest_group, _messages
        except Exception as e:
            raise e

    def _get_deployment_latencies_to_alert(self, metadata=None):
        if metadata is None:
            return None

        if "_latency_per_deployment" in metadata:
            # Translate model_id to -> api_base
            # _latency_per_deployment is a dictionary that looks like this:
            """
            _latency_per_deployment: {
                api_base: 0.01336697916666667
            }
            """
            _message_to_send = ""
            _deployment_latencies = metadata["_latency_per_deployment"]
            if len(_deployment_latencies) == 0:
                return None
            _deployment_latency_map: dict | None = None
            try:
                # try sorting deployments by latency
                _deployment_latencies = sorted(_deployment_latencies.items(), key=lambda x: x[1])
                _deployment_latency_map = dict(_deployment_latencies)
            except Exception:
                pass

            if _deployment_latency_map is None:
                return

            for api_base, latency in _deployment_latency_map.items():
                _message_to_send += f"\n{api_base}: {round(latency, 2)}s"
            _message_to_send = "```" + _message_to_send + "```"
            return _message_to_send

    async def response_taking_too_long_callback(
        self,
        kwargs,  # kwargs to completion
        completion_response: object,  # response from completion
        start_time: datetime.datetime,
        end_time: datetime.datetime,  # start/end time
    ):
        if self.alerting is None or self.alert_types is None:
            return

        (
            time_difference_float,
            model,
            api_base,
            digest_group,
            messages,
        ) = self._response_taking_too_long_callback_helper(
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
        )
        if litellm.turn_off_message_logging or litellm.redact_messages_in_exceptions:
            messages = "Message not logged. litellm.redact_messages_in_exceptions=True"
        request_info = f"\nRequest Model: `{model}`\nAPI Base: `{_masked_api_base(api_base)}`\nMessages: `{messages}`"
        slow_message = f"`Responses are slow - {round(time_difference_float, 2)}s response time > Alerting threshold: {self.alerting_threshold}s`"
        alerting_metadata: dict[str, object] = {}
        if time_difference_float > self.alerting_threshold:
            # add deployment latencies to alert
            if kwargs is not None and "litellm_params" in kwargs and "metadata" in kwargs["litellm_params"]:
                _metadata: Final[dict] = kwargs["litellm_params"]["metadata"]
                request_info = add_key_name_and_team_to_alert(request_info=request_info, metadata=_metadata)

                _deployment_latency_map: Final = self._get_deployment_latencies_to_alert(metadata=_metadata)
                if _deployment_latency_map is not None:
                    request_info += f"\nAvailable Deployment Latencies\n{_deployment_latency_map}"

                if "alerting_metadata" in _metadata:
                    alerting_metadata = _metadata["alerting_metadata"]
            await self.send_alert(
                message=slow_message + request_info,
                level="Low",
                alert_type=AlertType.llm_too_slow,
                alerting_metadata=alerting_metadata,
                request_model=model,
                api_base=api_base,
                digest_group=digest_group,
            )

    async def async_update_daily_reports(self, deployment_metrics: DeploymentMetrics) -> int:
        """
        Store the perf by deployment in cache
        - Number of failed requests per deployment
        - Latency / output tokens per deployment

        'deployment_id:daily_metrics:failed_requests'
        'deployment_id:daily_metrics:latency_per_output_token'

        Returns
            int - count of metrics set (1 - if just latency, 2 - if failed + latency)
        """

        return_val = 0
        try:
            ## FAILED REQUESTS ##
            if deployment_metrics.failed_request:
                await self.internal_usage_cache.async_increment_cache(
                    key=f"{deployment_metrics.id}:{SlackAlertingCacheKeys.failed_requests_key.value}",
                    value=1,
                    parent_otel_span=None,  # no attached request, this is a background operation
                )

                return_val += 1

            ## LATENCY ##
            if deployment_metrics.latency_per_output_token is not None:
                await self.internal_usage_cache.async_increment_cache(
                    key=f"{deployment_metrics.id}:{SlackAlertingCacheKeys.latency_key.value}",
                    value=deployment_metrics.latency_per_output_token,
                    parent_otel_span=None,  # no attached request, this is a background operation
                )

                return_val += 1

            return return_val
        except Exception:
            return 0

    async def send_daily_reports(self, router: Router) -> bool:
        """
        Send a daily report on:
        - Top 5 deployments with most failed requests
        - Top 5 slowest deployments (normalized by latency/output tokens)

        Get the value from redis cache (if available) or in-memory and send it

        Cleanup:
        - reset values in cache -> prevent memory leak

        Returns:
            True -> if successfuly sent
            False -> if not sent
        """

        ids: Final = router.registry().names(kind="ids")

        # get keys
        failed_request_keys: Final = [f"{id}:{SlackAlertingCacheKeys.failed_requests_key.value}" for id in ids]
        latency_keys: Final = [f"{id}:{SlackAlertingCacheKeys.latency_key.value}" for id in ids]

        combined_metrics_keys: Final = failed_request_keys + latency_keys  # reduce cache calls

        combined_metrics_values: Final = await self.internal_usage_cache.async_batch_get_cache(
            keys=combined_metrics_keys
        )  # [1, 2, None, ..]

        if combined_metrics_values is None:
            return False

        metric_values: Final[list[float | None]] = [
            val if isinstance(val, (int, float)) else None for val in combined_metrics_values
        ]

        all_none = True
        for val in metric_values:
            if val is not None and val > 0:
                all_none = False
                break

        if all_none:
            return False

        failed_request_values: Final = metric_values[: len(failed_request_keys)]  # # [1, 2, None, ..]
        latency_values: Final = metric_values[len(failed_request_keys) :]

        # find top 5 failed
        ## Replace None values with a placeholder value (-1 in this case)
        placeholder_value = 0
        replaced_failed_values = [value if value is not None else placeholder_value for value in failed_request_values]

        ## Get the indices of top 5 keys with the highest numerical values (ignoring None and 0 values)
        top_5_failed = sorted(
            range(len(replaced_failed_values)),
            key=lambda i: replaced_failed_values[i],
            reverse=True,
        )[:5]
        top_5_failed = [index for index in top_5_failed if replaced_failed_values[index] > 0]

        # find top 5 slowest
        # Replace None values with a placeholder value (-1 in this case)
        placeholder_value = 0
        replaced_slowest_values: Final = [value if value is not None else placeholder_value for value in latency_values]

        # Get the indices of top 5 values with the highest numerical values (ignoring None and 0 values)
        top_5_slowest = sorted(
            range(len(replaced_slowest_values)),
            key=lambda i: replaced_slowest_values[i],
            reverse=True,
        )[:5]
        top_5_slowest = [index for index in top_5_slowest if replaced_slowest_values[index] > 0]

        # format alert -> return the litellm model name + api base
        message = f"\n\nTime: `{time.time()}`s\nHere are today's key metrics 📈: \n\n"

        message += "\n\n*❗️ Top Deployments with Most Failed Requests:*\n\n"
        if not top_5_failed:
            message += "\tNone\n"
        for i in range(len(top_5_failed)):
            key = failed_request_keys[top_5_failed[i]].split(":")[0]
            _deployment = router.registry().deployment_dict(key)
            if isinstance(_deployment, dict):
                deployment_name = require_attributes(
                    subscript(_deployment, "litellm_params"), _SupportsLookup, "get"
                ).get("model", "")
            else:
                return False

            api_base = _masked_api_base(
                litellm.get_api_base(
                    model=deployment_name,
                    optional_params=(_deployment["litellm_params"] if _deployment is not None else {}),
                )
            )
            if api_base is None:
                api_base = ""
            value = replaced_failed_values[top_5_failed[i]]
            message += (
                f"\t{i + 1}. Deployment: `{deployment_name}`, Failed Requests: `{value}`,  API Base: `{api_base}`\n"
            )

        message += "\n\n*😅 Top Slowest Deployments:*\n\n"
        if not top_5_slowest:
            message += "\tNone\n"
        for i in range(len(top_5_slowest)):
            key = latency_keys[top_5_slowest[i]].split(":")[0]
            _deployment = router.registry().deployment_dict(key)
            if _deployment is not None:
                deployment_name = require_attributes(
                    subscript(_deployment, "litellm_params"), _SupportsLookup, "get"
                ).get("model", "")
            else:
                deployment_name = ""
            api_base = _masked_api_base(
                litellm.get_api_base(
                    model=deployment_name,
                    optional_params=(_deployment["litellm_params"] if _deployment is not None else {}),
                )
            )
            value = round(replaced_slowest_values[top_5_slowest[i]], 3)
            message += f"\t{i + 1}. Deployment: `{deployment_name}`, Latency per output token: `{value}s/token`,  API Base: `{api_base}`\n\n"

        # cache cleanup -> reset values to 0
        latency_cache_keys: Final = [(key, 0) for key in latency_keys]
        failed_request_cache_keys: Final = [(key, 0) for key in failed_request_keys]
        combined_metrics_cache_keys: Final = latency_cache_keys + failed_request_cache_keys
        await self.internal_usage_cache.async_set_cache_pipeline(cache_list=combined_metrics_cache_keys)

        message += f"\n\nNext Run is at: `{time.time() + self.alerting_args.daily_report_frequency}`s"

        # send alert
        await self.send_alert(
            message=message,
            level="Low",
            alert_type=AlertType.daily_reports,
            alerting_metadata={},
        )

        return True

    async def response_taking_too_long(
        self,
        request_data: dict[str, object] | None = None,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        is_tool_call: bool = False,
    ):
        if self.alerting is None or self.alert_types is None:
            return

        if AlertType.llm_requests_hanging not in self.alert_types:
            return

        await self.hanging_request_check.add_request_to_hanging_request_check(
            request_data=request_data, user_api_key_dict=user_api_key_dict, is_tool_call=is_tool_call
        )

    async def failed_tracking_alert(self, error_message: str, failing_model: str):
        """
        Raise alert when tracking failed for specific model

        Args:
            error_message (str): Error message
            failing_model (str): Model that failed tracking
        """
        if self.alerting is None or self.alert_types is None:
            # do nothing if alerting is not switched on
            return
        if "failed_tracking_spend" not in self.alert_types:
            return

        _cache: Final[DualCache] = self.internal_usage_cache
        message: Final = "Failed Tracking Cost for " + error_message
        _cache_key: Final = f"budget_alerts:failed_tracking:{failing_model}"
        result: Final = await _cache.async_get_cache(key=_cache_key)
        if result is None:
            await self.send_alert(
                message=message,
                level="High",
                alert_type=AlertType.failed_tracking_spend,
                alerting_metadata={},
            )
            await _cache.async_set_cache(
                key=_cache_key,
                value="SENT",
                ttl=self.alerting_args.budget_alert_ttl,
            )

    async def budget_alerts(
        self,
        type: Literal[
            "token_budget",
            "user_budget",
            "soft_budget",
            "max_budget_alert",
            "team_budget",
            "organization_budget",
            "proxy_budget",
            "projected_limit_exceeded",
            "project_budget",
        ],
        user_info: CallInfo,
        owner_email_is_dedicated: bool = False,
    ):
        """
        Send a budget alert on slack or webhook

        Args:
            type: The type of budget alert to send
            user_info: The user info to send the alert for
            owner_email_is_dedicated: Skip the generic email because the percentage email already goes to the owner
        """
        ## PREVENTITIVE ALERTING ## - https://github.com/BerriAI/litellm/issues/2727
        # - Alert once within 24hr period
        # - Cache this information
        # - Don't re-alert, if alert already sent

        if self.alerting is None or self.alert_types is None:
            # do nothing if alerting is not switched on
            return
        if "budget_alerts" not in self.alert_types:
            return

        # Get the appropriate budget alert type handler
        budget_alert_class: Final = get_budget_alert_type(type)
        user_info_str: Final = self._get_user_info_str(user_info)
        event_message = (
            "Team Member Budget: "
            if user_info.event_group == Litellm_EntityType.TEAM_MEMBER
            else budget_alert_class.get_event_message()
        )

        # Set default event unless we're in projected_limit_exceeded
        event: (
            Literal["budget_crossed", "threshold_crossed", "projected_limit_exceeded", "soft_budget_crossed"] | None
        ) = "projected_limit_exceeded" if type == "projected_limit_exceeded" else None

        # percent of max_budget left to spend
        if user_info.max_budget is None and user_info.soft_budget is None:
            return

        event, event_message = self._get_event_and_event_message(
            event=event,
            user_info=user_info,
            event_message=event_message,
        )

        # send alert
        if event is not None and user_info.event_group is not None:
            include_budget_email: Final = not owner_email_is_dedicated and uses_generic_budget_email(type, event)
            if not any(channel in self.alerting for channel in ("slack", "ms_teams", "webhook")) and not (
                include_budget_email and "email" in self.alerting
            ):
                return
            webhook_event: Final = WebhookEvent(
                event=event,
                event_message=event_message,
                spend=user_info.spend,
                max_budget=user_info.max_budget,
                soft_budget=user_info.soft_budget,
                token=user_info.token,
                customer_id=user_info.customer_id,
                user_id=user_info.user_id,
                team_id=user_info.team_id,
                team_alias=user_info.team_alias,
                organization_id=user_info.organization_id,
                project_id=user_info.project_id,
                user_email=user_info.user_email,
                key_alias=user_info.key_alias,
                tag=user_info.tag,
                model_access_group=user_info.model_access_group,
                projected_exceeded_date=user_info.projected_exceeded_date,
                projected_spend=user_info.projected_spend,
                event_group=user_info.event_group,
                alert_emails=user_info.alert_emails,
                max_budget_alert_emails=user_info.max_budget_alert_emails,
            )
            await self.send_alert(
                message=event_message + "\n\n" + user_info_str,
                level="High",
                alert_type=AlertType.budget_alerts,
                user_info=webhook_event,
                alerting_metadata={},
                include_budget_email=include_budget_email,
            )

            return
        return

    def _get_event_and_event_message(
        self,
        user_info: CallInfo,
        event: Literal["budget_crossed", "threshold_crossed", "soft_budget_crossed", "projected_limit_exceeded"] | None,
        event_message: str,
    ) -> tuple[
        Literal["budget_crossed", "threshold_crossed", "soft_budget_crossed", "projected_limit_exceeded"] | None,
        str,
    ]:
        """
        Get the event and event message for a budget alert

        This will append any new information to the event_message

        Handles Max Budget and Soft Budget Alerts
        """
        percent_left: Final[float] = self._get_percent_of_max_budget_left(user_info=user_info)

        #####################################################################
        # SOFT BUDGET CHECK
        # Check if the key/team/user has a soft budget set and they have crossed it
        #####################################################################
        if user_info.soft_budget is not None:
            if user_info.spend >= user_info.soft_budget:
                event = "soft_budget_crossed"
                event_message += f"Total Soft Budget:`{user_info.soft_budget}`"

        #####################################################################
        # MAX BUDGET CHECK
        # Check if the key/team/user has a max budget set and they have either
        ## a. Crossed their max budget
        ## b. Either 5% or 15% of their max budget is left
        #####################################################################
        if user_info.max_budget is not None:
            if user_info.spend >= user_info.max_budget:
                event = "budget_crossed"
                event_message += f"Budget Crossed\n Total Budget:`{user_info.max_budget}`"
            elif percent_left <= SLACK_ALERTING_THRESHOLD_5_PERCENT:
                event = "threshold_crossed"
                event_message += "5% or less of budget remaining"
            elif percent_left <= SLACK_ALERTING_THRESHOLD_15_PERCENT:
                event = "threshold_crossed"
                event_message += "15% or less of budget remaining"

        return event, event_message

    def _get_percent_of_max_budget_left(self, user_info: CallInfo) -> float:
        """
        Get the percent of the max budget that is left
        """
        percent_left: float = 0.0
        current_spend: Final[float] = user_info.spend
        max_budget: Final[float | None] = user_info.max_budget
        if max_budget is None:
            return percent_left
        if max_budget <= 0:
            return percent_left
        percent_left = (max_budget - current_spend) / max_budget
        return percent_left

    def _get_user_info_str(self, user_info: CallInfo) -> str:
        """
        Create a standard message for a budget alert
        """
        _all_fields_as_dict: Final[dict[str, object]] = user_info.model_dump(exclude_none=True)
        _all_fields_as_dict.pop("token", None)
        msg = ""
        for k, v in _all_fields_as_dict.items():
            if isinstance(v, Litellm_EntityType):
                v = v.value
            msg += f"*{k}:* `{v}`\n"

        return msg

    async def customer_spend_alert(
        self,
        token: str | None,
        key_alias: str | None,
        end_user_id: str | None,
        response_cost: float | None,
        max_budget: float | None,
    ):
        if (
            self.alerting is not None
            and "webhook" in self.alerting
            and end_user_id is not None
            and token is not None
            and response_cost is not None
        ):
            # log customer spend
            event: Final = WebhookEvent(
                spend=response_cost,
                max_budget=max_budget,
                token=token,
                customer_id=end_user_id,
                user_id=None,
                team_id=None,
                user_email=None,
                key_alias=key_alias,
                projected_exceeded_date=None,
                projected_spend=None,
                event="spend_tracked",
                event_group=Litellm_EntityType.END_USER,
                event_message=f"Customer spend tracked. Customer={end_user_id}, spend={response_cost}",
            )

            await self.send_webhook_alert(webhook_event=event)

    def _count_outage_alerts(self, alerts: list[int]) -> str:
        """
        Parameters:
        - alerts: List[int] -> list of error codes (either 408 or 500+)

        Returns:
        - str -> formatted string. This is an alert message, giving a human-friendly description of the errors.
        """
        error_breakdown: Final = {"Timeout Errors": 0, "API Errors": 0, "Unknown Errors": 0}
        for alert in alerts:
            if alert == 408:
                error_breakdown["Timeout Errors"] += 1
            elif alert >= 500:
                error_breakdown["API Errors"] += 1
            else:
                error_breakdown["Unknown Errors"] += 1

        error_msg = ""
        for key, value in error_breakdown.items():
            if value > 0:
                error_msg += f"\n{key}: {value}\n"

        return error_msg

    def _outage_alert_msg_factory(
        self,
        alert_type: Literal["Major", "Minor"],
        key: Literal["Model", "Region"],
        key_val: str,
        provider: str,
        api_base: str | None,
        outage_value: BaseOutageModel,
    ) -> str:
        """Format an alert message for slack"""
        headers: Final = {f"{key} Name": key_val, "Provider": provider}
        if api_base is not None:
            headers["API Base"] = api_base

        headers_str = "\n"
        for k, v in headers.items():
            headers_str += f"*{k}:* `{v}`\n"
        return f"""\n\n
*⚠️ {alert_type} Service Outage*

{headers_str}

*Errors:*
{self._count_outage_alerts(alerts=outage_value["alerts"])}

*Last Check:* `{round(time.time() - outage_value["last_updated_at"], 4)}s ago`\n\n
"""

    async def region_outage_alerts(
        self,
        exception: APIError,
        deployment_id: str,
    ) -> None:
        """
        Send slack alert if specific provider region is having an outage.

        Track for 408 (Timeout) and >=500 Error codes
        """
        ## CREATE (PROVIDER+REGION) ID ##
        if self.llm_router is None:
            return

        deployment: Final = self.llm_router.registry().deployment(deployment_id)

        if deployment is None:
            return

        model = deployment.litellm_params.model
        ### GET PROVIDER ###
        provider = deployment.litellm_params.custom_llm_provider
        if provider is None:
            model, provider, _, _ = litellm.get_llm_provider(model=model)

        ### GET REGION ###
        region_name = deployment.litellm_params.region_name
        if region_name is None:
            region_name = litellm.utils._get_model_region(
                custom_llm_provider=provider, litellm_params=deployment.litellm_params
            )

        if region_name is None:
            return

        ### UNIQUE CACHE KEY ###
        cache_key: Final = provider + region_name

        outage_value: ProviderRegionOutageModel | None = await self.internal_usage_cache.async_get_cache(key=cache_key)

        # Convert deployment_ids back to set if it was stored as a list
        if outage_value is not None:
            outage_value = self._restore_outage_value_from_cache(outage_value)

        if (
            getattr(exception, "status_code", None) is None
            or (exception.status_code != 408 and exception.status_code < 500)
            or self.llm_router is None
        ):
            return

        if outage_value is None:
            _deployment_set = set()
            _deployment_set.add(deployment_id)
            outage_value = ProviderRegionOutageModel(
                provider_region_id=cache_key,
                alerts=[exception.status_code],
                minor_alert_sent=False,
                major_alert_sent=False,
                last_updated_at=time.time(),
                deployment_ids=_deployment_set,
            )

            ## add to cache ##
            # Convert set to list for JSON serialization
            cache_value = self._prepare_outage_value_for_cache(outage_value)
            await self.internal_usage_cache.async_set_cache(
                key=cache_key,
                value=cache_value,
                ttl=self.alerting_args.region_outage_alert_ttl,
            )
            return

        if len(outage_value["alerts"]) < self.alerting_args.max_outage_alert_list_size:
            outage_value["alerts"].append(exception.status_code)
        else:  # prevent memory leaks
            pass
        _deployment_set = outage_value["deployment_ids"]
        _deployment_set.add(deployment_id)
        outage_value["deployment_ids"] = _deployment_set
        outage_value["last_updated_at"] = time.time()

        ## MINOR OUTAGE ALERT SENT ##
        if (
            outage_value["minor_alert_sent"] is False
            and len(outage_value["alerts"]) >= self.alerting_args.minor_outage_alert_threshold
            and len(_deployment_set) > 1  # make sure it's not just 1 bad deployment
        ):
            msg = self._outage_alert_msg_factory(
                alert_type="Minor",
                key="Region",
                key_val=region_name,
                api_base=None,
                outage_value=outage_value,
                provider=provider,
            )
            # send minor alert
            await self.send_alert(
                message=msg,
                level="Medium",
                alert_type=AlertType.outage_alerts,
                alerting_metadata={},
            )
            # set to true
            outage_value["minor_alert_sent"] = True

        ## MAJOR OUTAGE ALERT SENT ##
        elif (
            outage_value["major_alert_sent"] is False
            and len(outage_value["alerts"]) >= self.alerting_args.major_outage_alert_threshold
            and len(_deployment_set) > 1  # make sure it's not just 1 bad deployment
        ):
            msg = self._outage_alert_msg_factory(
                alert_type="Major",
                key="Region",
                key_val=region_name,
                api_base=None,
                outage_value=outage_value,
                provider=provider,
            )

            # send minor alert
            await self.send_alert(
                message=msg,
                level="High",
                alert_type=AlertType.outage_alerts,
                alerting_metadata={},
            )
            # set to true
            outage_value["major_alert_sent"] = True

        ## update cache ##
        # Convert set to list for JSON serialization
        cache_value = self._prepare_outage_value_for_cache(outage_value)
        await self.internal_usage_cache.async_set_cache(key=cache_key, value=cache_value)

    async def outage_alerts(
        self,
        exception: APIError,
        deployment_id: str,
    ) -> None:
        """
        Send slack alert if model is badly configured / having an outage (408, 401, 429, >=500).

        key = model_id

        value = {
        - model_id
        - threshold
        - alerts []
        }

        ttl = 1hr
        max_alerts_size = 10
        """
        try:
            outage_value: OutageModel | None = await self.internal_usage_cache.async_get_cache(key=deployment_id)
            if (
                getattr(exception, "status_code", None) is None
                or (exception.status_code != 408 and exception.status_code < 500)
                or self.llm_router is None
            ):
                return

            ### EXTRACT MODEL DETAILS ###
            deployment: Final = self.llm_router.registry().deployment(deployment_id)
            if deployment is None:
                return

            model = deployment.litellm_params.model
            provider = deployment.litellm_params.custom_llm_provider
            if provider is None:
                try:
                    model, provider, _, _ = litellm.get_llm_provider(model=model)
                except Exception:
                    provider = ""
            api_base: Final = _masked_api_base(
                litellm.get_api_base(model=model, optional_params=deployment.litellm_params)
            )

            if outage_value is None:
                outage_value = OutageModel(
                    model_id=deployment_id,
                    alerts=[exception.status_code],
                    minor_alert_sent=False,
                    major_alert_sent=False,
                    last_updated_at=time.time(),
                )

                ## add to cache ##
                await self.internal_usage_cache.async_set_cache(
                    key=deployment_id,
                    value=outage_value,
                    ttl=self.alerting_args.outage_alert_ttl,
                )
                return

            if len(outage_value["alerts"]) < self.alerting_args.max_outage_alert_list_size:
                outage_value["alerts"].append(exception.status_code)
            else:  # prevent memory leaks
                pass

            outage_value["last_updated_at"] = time.time()

            ## MINOR OUTAGE ALERT SENT ##
            if (
                outage_value["minor_alert_sent"] is False
                and len(outage_value["alerts"]) >= self.alerting_args.minor_outage_alert_threshold
            ):
                msg = self._outage_alert_msg_factory(
                    alert_type="Minor",
                    key="Model",
                    key_val=model,
                    api_base=api_base,
                    outage_value=outage_value,
                    provider=provider,
                )
                # send minor alert
                await self.send_alert(
                    message=msg,
                    level="Medium",
                    alert_type=AlertType.outage_alerts,
                    alerting_metadata={},
                )
                # set to true
                outage_value["minor_alert_sent"] = True
            elif (
                outage_value["major_alert_sent"] is False
                and len(outage_value["alerts"]) >= self.alerting_args.major_outage_alert_threshold
            ):
                msg = self._outage_alert_msg_factory(
                    alert_type="Major",
                    key="Model",
                    key_val=model,
                    api_base=api_base,
                    outage_value=outage_value,
                    provider=provider,
                )
                # send minor alert
                await self.send_alert(
                    message=msg,
                    level="High",
                    alert_type=AlertType.outage_alerts,
                    alerting_metadata={},
                )
                # set to true
                outage_value["major_alert_sent"] = True

            ## update cache ##
            # Convert set to list for JSON serialization
            cache_value: Final = self._prepare_outage_value_for_cache(outage_value)
            await self.internal_usage_cache.async_set_cache(key=deployment_id, value=cache_value)
        except Exception:
            pass

    async def model_added_alert(self, model_name: str, litellm_model_name: str, passed_model_info: object):
        base_model_from_user: Final = attribute_or_none(passed_model_info, "base_model")
        model_info = {}
        base_model = ""
        if base_model_from_user is not None:
            model_info = litellm.model_cost.get(base_model_for_pricing(base_model_from_user) or litellm_model_name, {})
            base_model = f"Base Model: `{base_model_from_user}`\n"
        else:
            model_info = litellm.model_cost.get(litellm_model_name, {})
        model_info_str = ""
        for k, v in model_info.items():
            if k == "input_cost_per_token" or k == "output_cost_per_token":
                # when converting to string it should not be 1.63e-06
                v = f"{v:.8f}"

            model_info_str += f"{k}: {v}\n"

        message: Final = f"""
*🚅 New Model Added*
Model Name: `{model_name}`
{base_model}

Usage OpenAI Python SDK:
```
import openai
client = openai.OpenAI(
    api_key="your_api_key",
    base_url={os.getenv("PROXY_BASE_URL", "http://0.0.0.0:4000")}
)

response = client.chat.completions.create(
    model="{model_name}", # model to send to the proxy
    messages = [
        {{
            "role": "user",
            "content": "this is a test request, write a short poem"
        }}
    ]
)
```

Model Info: 
```
{model_info_str}
```
"""

        alert_val: Final = self.send_alert(
            message=message,
            level="Low",
            alert_type=AlertType.new_model_added,
            alerting_metadata={},
        )

        if alert_val is not None and asyncio.iscoroutine(alert_val):
            await alert_val

    def _deprecation_alerts_enabled(self) -> bool:
        return self.alerting is not None and AlertType.model_deprecation_warnings in self.alert_types

    async def send_model_deprecation_alert(
        self,
        llm_router: Router | None = None,
        pod_lock_manager: "PodLockManager | None" = None,
    ) -> bool:
        """Alert on the router's deprecated and imminent models, True when one was sent

        The daily lock is claimed only once there is something to say, so an empty pass never blocks a
        later real one, and a sent alert is stamped in the shared cache for a day so sibling pods stop asking
        """
        if not self._deprecation_alerts_enabled() or not await self.model_deprecations_enabled():
            return False

        from litellm.proxy.common_utils.model_deprecation import (
            collect_model_deprecations,
            format_deprecation_alert_message,
        )

        snapshot: Final = collect_model_deprecations(llm_router=llm_router)
        message: Final = format_deprecation_alert_message(snapshot)
        if message is None:
            return False
        if not await self._claimed_deprecation_alert_window(pod_lock_manager):
            return False

        level: Final[Literal["Low", "Medium", "High"]] = "High" if snapshot.deprecated else "Medium"

        await self.send_alert(
            message=message,
            level=level,
            alert_type=AlertType.model_deprecation_warnings,
            alerting_metadata={
                "deprecated_count": len(snapshot.deprecated),
                "imminent_count": len(snapshot.imminent),
                "upcoming_count": len(snapshot.upcoming),
            },
        )
        await self.internal_usage_cache.async_set_cache(
            key=SlackAlertingCacheKeys.deprecation_alert_sent_key.value,
            value=time.time(),
            ttl=self.alerting_args.model_deprecation_alert_ttl,
        )
        return True

    async def _claimed_deprecation_alert_window(self, pod_lock_manager: "PodLockManager | None") -> bool:
        """Without a redis backed lock there is no fleet to coordinate, so a lone pod always alerts"""
        if pod_lock_manager is None:
            return True
        return (
            await pod_lock_manager.acquire_lock(
                cronjob_id=SLACK_MODEL_DEPRECATION_LOCK_ID,
                ttl=self.alerting_args.model_deprecation_alert_ttl,
                allow_reentrant=False,
            )
        ) is not False

    async def _deprecation_alert_sent_within_a_day(self) -> bool:
        return (
            await self.internal_usage_cache.async_get_cache(key=SlackAlertingCacheKeys.deprecation_alert_sent_key.value)
        ) is not None

    async def _run_deprecation_alert_pass(
        self, llm_router: Router | None, pod_lock_manager: "PodLockManager | None"
    ) -> bool:
        if llm_router is None or not self._deprecation_alerts_enabled():
            return False
        if await self._deprecation_alert_sent_within_a_day():
            return False
        return await self.send_model_deprecation_alert(llm_router=llm_router, pod_lock_manager=pod_lock_manager)

    async def run_scheduled_deprecation_check(
        self,
        get_llm_router: Callable[[], Router | None] = _proxy_llm_router,
        pod_lock_manager: "PodLockManager | None" = None,
    ) -> None:
        """Poll every pass for a loaded router, the alert being on, and no alert in the last day, then alert

        A pass that could not alert (no router yet, alert type off, a sibling pod holds the daily lock, or a
        redis blip at claim time) is retried on the next poll instead of costing a day, while a pass that
        raised (a missing webhook, say) backs off a full day so a misconfiguration logs once, not every poll
        """
        while True:
            try:
                await self._run_deprecation_alert_pass(get_llm_router(), pod_lock_manager)
            except Exception as e:  # noqa: BLE001  # a failed alert must not kill the loop
                verbose_proxy_logger.exception("Error in model deprecation alert loop: %s", e)
                await asyncio.sleep(DEFAULT_DEPRECATION_CHECK_INTERVAL_SECONDS)
                continue
            await asyncio.sleep(DEPRECATION_IDLE_POLL_SECONDS)

    def alert_summary_webhooks(self) -> tuple[tuple[AlertSummaryGroup, str], ...]:
        """`performance_alerts` is the All alerts subscription. A webhook on it already receives every summary line,
        so it is left out of the service and spend summaries."""
        everything: Final = self._summary_webhooks(AlertType.performance_alerts)

        def narrower(group: AlertSummaryGroup, alert_type: AlertType) -> tuple[tuple[AlertSummaryGroup, str], ...]:
            return tuple(
                (group, webhook) for webhook in self._summary_webhooks(alert_type) if webhook not in everything
            )

        return (
            *(("all", webhook) for webhook in everything),
            *narrower("service", AlertType.service_alerts),
            *narrower("spend", AlertType.spend_alerts),
        )

    def _summary_webhooks(self, alert_type: AlertType) -> tuple[str, ...]:
        if not self.alerting or "slack" not in self.alerting or alert_type not in self.alert_types:
            return ()
        destination: Final = self._slack_webhook_url(alert_type)
        if isinstance(destination, list):
            return tuple(dict.fromkeys(destination))
        return (destination,) if destination else ()

    async def send_performance_alert_summary(self, webhook: str, message: str) -> bool:
        response: Final = await self.async_http_handler.post(
            url=webhook, headers={"Content-Type": "application/json"}, data=json.dumps({"text": message})
        )
        return response.status_code == 200

    async def send_webhook_alert(self, webhook_event: WebhookEvent | AgentChangeEvent) -> bool:
        """
        Sends structured alert to webhook, if set.

        Returns -> True if sent, False if not.

        Raises Exception
            - if WEBHOOK_URL is not set
        """

        webhook_url: Final = os.getenv("WEBHOOK_URL", None)
        if webhook_url is None:
            raise Exception("Missing webhook_url from environment")

        payload: Final = webhook_event.model_dump_json()
        headers: Final = {"Content-type": "application/json"}

        response: Final = await self.async_http_handler.post(
            url=webhook_url,
            headers=headers,
            data=payload,
        )
        if response.status_code == 200:
            return True
        else:
            print("Error sending webhook alert. Error=", response.text)  # noqa: T201

        return False

    async def _check_if_using_premium_email_feature(
        self,
        premium_user: bool,
        email_logo_url: str | None = None,
        email_support_contact: str | None = None,
    ):
        from litellm.proxy.proxy_server import CommonProxyErrors, premium_user

        if premium_user is not True:
            if email_logo_url is not None or email_support_contact is not None:
                raise ValueError(f"Trying to Customize Email Alerting\n {CommonProxyErrors.not_premium_user.value}")

    async def _construct_user_invitation_link(
        self, recipient_user_id: str | None, base_url: str, invited_by_proxy_admin: str | None = None
    ) -> str:
        from litellm.proxy.management_helpers.user_invitation import (
            welcome_mail_invitation,
        )
        from litellm.proxy.proxy_server import prisma_client

        if recipient_user_id is None or prisma_client is None:
            return base_url

        try:
            existing_invitations: Final = TypeAdapter(list[InvitationModel]).validate_python(
                await InvitationLinkRepository(prisma_client).table.find_many(  # pyright: ignore[reportAny]  # untyped prisma boundary (any-ok), result validated by TypeAdapter
                    where={"user_id": recipient_user_id},
                    order={"created_at": "desc"},
                ),
                from_attributes=True,
            )
            invitation: Final = TypeAdapter(InvitationModel).validate_python(
                await welcome_mail_invitation(
                    invitee=recipient_user_id,
                    invited_by_proxy_admin=invited_by_proxy_admin,
                    latest=existing_invitations[0] if existing_invitations else None,
                ),
                from_attributes=True,
            )
        except Exception as e:  # noqa: BLE001  # best-effort link build; any DB/creation failure falls back to base_url
            verbose_proxy_logger.error(
                "Error creating invitation link for user_id %s: %s",
                recipient_user_id,
                str(e),
            )
            return base_url

        return f"{base_url.rstrip('/')}/ui/onboarding?invitation_id={invitation.id}"

    async def send_key_created_or_user_invited_email(
        self, webhook_event: WebhookEvent, virtual_key: str | None = None
    ) -> bool:
        try:
            from litellm.proxy.utils import send_email

            if self.alerting is None or "email" not in self.alerting:
                # do nothing if user does not want email alerts
                verbose_proxy_logger.error(
                    "Error sending email alert - 'email' not in self.alerting %s",
                    self.alerting,
                )
                return False
            from litellm.proxy.proxy_server import premium_user, prisma_client

            email_logo_url = os.getenv("SMTP_SENDER_LOGO", os.getenv("EMAIL_LOGO_URL", None))
            email_support_contact = os.getenv("EMAIL_SUPPORT_CONTACT", None)
            await self._check_if_using_premium_email_feature(premium_user, email_logo_url, email_support_contact)
            if email_logo_url is None:
                email_logo_url = LITELLM_LOGO_URL
            if email_support_contact is None:
                email_support_contact = LITELLM_SUPPORT_CONTACT

            event_name: Final = webhook_event.event_message
            recipient_email = webhook_event.user_email
            recipient_user_id: Final = webhook_event.user_id
            if recipient_email is None and recipient_user_id is not None and prisma_client is not None:
                user_row = await UserRepository(prisma_client).table.find_unique(where={"user_id": recipient_user_id})

                if user_row is not None:
                    recipient_email = user_row.user_email

            key_token: Final = webhook_event.token
            key_budget: Final = webhook_event.max_budget
            base_url: Final = os.getenv("PROXY_BASE_URL", "http://0.0.0.0:4000")

            email_html_content = "Alert from LiteLLM Server"
            if recipient_email is None:
                verbose_proxy_logger.error(
                    "Trying to send email alert to no recipient",
                    extra=webhook_event.dict(),
                )

            if webhook_event.event == "key_created":
                email_html_content = KEY_CREATED_EMAIL_TEMPLATE.format(
                    email_logo_url=email_logo_url,
                    recipient_email=recipient_email,
                    key_budget=key_budget,
                    key_token=html.escape(_key_shown_in_email(virtual_key or key_token or "")),
                    base_url=base_url,
                    email_support_contact=email_support_contact,
                )
            elif webhook_event.event == "internal_user_created":
                # GET TEAM NAME
                team_id: Final = webhook_event.team_id
                team_name = "Default Team"
                if team_id is not None and prisma_client is not None:
                    team_row: Final = await TeamRepository(prisma_client).table.find_unique(where={"team_id": team_id})
                    if team_row is not None:
                        team_name = team_row.team_alias or "-"
                invitation_link: Final = await self._construct_user_invitation_link(
                    recipient_user_id=recipient_user_id,
                    base_url=base_url,
                    invited_by_proxy_admin=webhook_event.invited_by_proxy_admin,
                )
                email_html_content = USER_INVITED_EMAIL_TEMPLATE.format(
                    email_logo_url=email_logo_url,
                    recipient_email=recipient_email,
                    team_name=team_name,
                    base_url=invitation_link,
                    email_support_contact=email_support_contact,
                )
            else:
                verbose_proxy_logger.error(
                    "Trying to send email alert on unknown webhook event",
                    extra=webhook_event.model_dump(),
                )

            webhook_event.model_dump_json()
            email_event: Final = {
                "to": recipient_email,
                "subject": f"LiteLLM: {event_name}",
                "html": email_html_content,
            }

            return await send_email(
                receiver_email=email_event["to"],
                subject=email_event["subject"],
                html=email_event["html"],
            )

        except Exception as e:
            verbose_proxy_logger.error("Error sending email alert %s", str(e))
            return False

    async def _deliver_budget_event(
        self,
        event: WebhookEvent,
        message: str,
        level: Literal["Low", "Medium", "High"],
        identity: str,
        include_email: bool,
    ) -> None:
        alerting: Final = self.alerting or ()
        chat_message: Final = self._format_chat_message(message, level, AlertType.budget_alerts, {}, {})
        redis: Final = self.internal_usage_cache.redis_cache
        lease: Final = RedisDeliveryLease(redis) if redis is not None else None
        endpoints: Final[tuple[tuple[_BudgetChatTransport, str | None, Mapping[str, str], str], ...]] = (
            ("webhook", os.getenv("WEBHOOK_URL"), {"Content-type": "application/json"}, event.model_dump_json()),
            (
                "ms_teams",
                get_ms_teams_webhook_url(),
                MS_TEAMS_ALERT_HEADERS,
                json.dumps(build_ms_teams_payload(chat_message)),
            ),
        )
        destinations: Final[tuple[tuple[BudgetDelivery, str, DestinationSender], ...]] = tuple(
            (
                self._budget_chat_delivery[channel],
                channel + ":" + _destination_digest(url or ""),
                partial(
                    self._post_budget_alert, url, headers, payload, chat_message if channel == "ms_teams" else None
                ),
            )
            for channel, url, headers, payload in endpoints
            if channel in alerting
        )
        await asyncio.gather(
            *(
                delivery.deliver(
                    key=f"{identity}:{destination}",
                    send=send,
                    ttl=self.alerting_args.budget_alert_ttl,
                    lease=lease,
                )
                for delivery, destination, send in destinations
            ),
            *(
                (self._deliver_budget_slack(chat_message, message, level, identity, lease),)
                if "slack" in alerting
                else ()
            ),
            *((self._deliver_budget_emails(event, identity, lease),) if include_email and "email" in alerting else ()),
        )

    def _budget_webhooks(self) -> tuple[str, ...]:
        if "slack" not in (self.alerting or ()) or AlertType.budget_alerts not in self.alert_types:
            return ()
        urls: Final = self._slack_webhook_url(AlertType.budget_alerts)
        return tuple(urls) if isinstance(urls, list) else (urls,) if urls else ()

    async def _deliver_budget_slack(
        self,
        chat_message: str,
        message: str,
        level: Literal["Low", "Medium", "High"],
        identity: str,
        lease: RedisDeliveryLease | None,
    ) -> None:
        urls: Final = self._budget_webhooks()
        if not urls:
            verbose_proxy_logger.warning("Budget Slack destination has no configured webhook URL")
            return
        config: Final = self.alert_type_config.get(AlertType.budget_alerts.value)
        if config is not None and config.digest:
            text: Final = _digest_text(
                "budget_alerts", level, datetime.datetime.now(datetime.timezone.utc).astimezone(), message
            )
            await asyncio.gather(
                *(
                    self._budget_digests.enqueue(identity, url, text, config.digest_interval, self.max_queue_size)
                    for url in urls
                )
            )
            return
        await asyncio.gather(
            *(
                self._budget_chat_delivery["slack"].deliver(
                    key=f"{identity}:slack:{_destination_digest(url)}",
                    send=partial(
                        self._post_budget_alert,
                        url,
                        {"Content-type": "application/json"},
                        json.dumps({"text": chat_message}),
                        chat_message,
                    ),
                    ttl=self.alerting_args.budget_alert_ttl,
                    lease=lease,
                )
                for url in urls
            )
        )

    async def _deliver_budget_emails(
        self,
        event: WebhookEvent,
        identity: str,
        lease: RedisDeliveryLease | None,
    ) -> None:
        if identity in self._budget_email_events or len(self._budget_email_events) >= 32:
            return
        self._budget_email_events.add(identity)
        try:
            async with self._budget_email_slots:
                addresses: Final = await self._resolve_budget_email_recipients(event)
                for offset in range(0, len(addresses), 8):
                    await asyncio.gather(
                        *(
                            self._budget_email_delivery.deliver(
                                key=f"{identity}:email:{_destination_digest(address)}",
                                send=partial(self._send_budget_email, event, address, identity),
                                ttl=self.alerting_args.budget_alert_ttl,
                                lease=lease,
                            )
                            for address in addresses[offset : offset + 8]
                        )
                    )
        except Exception as error:  # noqa: BLE001  # email discovery cannot prevent other destinations from delivering
            verbose_proxy_logger.warning("Budget email recipient resolution failed (%s)", type(error).__name__)
        finally:
            self._budget_email_events.discard(identity)

    async def _resolve_budget_email_recipients(self, event: WebhookEvent) -> tuple[str, ...]:
        """Reuse successful Team membership snapshots for five seconds, bounded to 128 teams per instance."""
        team_id: Final = event.team_id if event.event_group == Litellm_EntityType.TEAM else None
        cached: Final = self._budget_team_recipient_cache.get(team_id) if team_id is not None else None
        if cached is not None:
            return cached
        addresses: Final = tuple(
            dict.fromkeys(await asyncio.wait_for(self._budget_email_recipient_resolver(event), timeout=10))
        )
        if team_id is not None:
            self._budget_team_recipient_cache[team_id] = addresses
        return addresses

    async def _send_budget_email(self, event: WebhookEvent, address: str, identity: str) -> DeliveryOutcome:
        from litellm.proxy.proxy_server import premium_user
        from litellm.proxy.utils import send_email

        await self._check_if_using_premium_email_feature(
            premium_user,
            os.getenv("SMTP_SENDER_LOGO", os.getenv("EMAIL_LOGO_URL")),
            os.getenv("EMAIL_SUPPORT_CONTACT"),
        )
        subject, html = render_budget_email(event)

        async def send(message_id: str) -> bool:
            return await send_email(receiver_email=address, subject=subject, html=html, message_id=message_id)

        accepted: Final = await send_budget_reminder(
            self.internal_usage_cache,
            f"{identity}:email:{_destination_digest(address)}",
            self.alerting_args.budget_alert_ttl,
            send,
        )
        return "sent" if accepted else "failed"

    async def _post_budget_alert(
        self, url: str | None, headers: Mapping[str, str], payload: str, chat_text: str | None = None
    ) -> DeliveryOutcome:
        if url is None:
            verbose_proxy_logger.warning("Budget alert destination has no configured webhook URL")
            return "failed"
        try:
            response: Final = await self.async_http_handler.post(url=url, headers=dict(headers), data=payload)
            return "sent" if response.is_success else "failed"
        finally:
            if chat_text is not None and self.alerting_args.log_to_console:
                verbose_proxy_logger.warning({"text": chat_text})

    async def send_alert(
        self,
        message: str,
        level: Literal["Low", "Medium", "High"],
        alert_type: AlertType | AgentChangeAlertType,
        alerting_metadata: Mapping[str, object],
        user_info: WebhookEvent | None = None,
        request_model: str | None = None,
        api_base: str | None = None,
        include_budget_email: bool = True,
        digest_group: str | None = None,
        **kwargs: object,
    ) -> None:
        if self.alerting is None:
            return
        if alert_type not in self.selected_alert_types():
            return
        if self.alerting:
            self._ensure_periodic_flush_task()
        if alert_type == AlertType.budget_alerts and user_info is not None:
            identity: Final = "budget_alerts:v2:" + _destination_digest(
                json.dumps((user_info.event_group.value, user_info.event, get_budget_entity_id(user_info)))
            )
            await self._deliver_budget_event(
                user_info,
                message,
                level,
                identity,
                include_budget_email and not uses_dedicated_budget_email(user_info.event),
            )
            return
        if "slack" not in self.alerting and MS_TEAMS_ALERTING_DESTINATION not in self.alerting:
            return
        formatted: Final = self._format_chat_message(message, level, alert_type, alerting_metadata, kwargs)
        if MS_TEAMS_ALERTING_DESTINATION in self.alerting:
            self._enqueue_ms_teams_alert(formatted_message=formatted, alert_type=alert_type)
        if "slack" in self.alerting:
            await self._enqueue_slack_alert(
                formatted, message, level, alert_type, request_model, api_base, digest_group
            )
        if len(self.log_queue) >= self.batch_size:
            await self.flush_queue()

    def _format_chat_message(
        self,
        message: str,
        level: Literal["Low", "Medium", "High"],
        alert_type: AlertType | AgentChangeAlertType,
        alerting_metadata: Mapping[str, object],
        extra: Mapping[str, object],
    ) -> str:
        from datetime import datetime

        current_time: Final = datetime.now().strftime("%H:%M:%S")
        _proxy_base_url: Final = os.getenv("PROXY_BASE_URL", None)
        alert_type_name: Final = getattr(alert_type, "name", alert_type)
        alert_type_formatted: Final = f"Alert type: `{alert_type_name}`"
        if alert_type == "daily_reports" or alert_type == "new_model_added":
            formatted_message = alert_type_formatted + message
        else:
            formatted_message = (
                f"{alert_type_formatted}\nLevel: `{level}`\nTimestamp: `{current_time}`\n\nMessage: {message}"
            )

        if extra:
            for key, value in extra.items():
                formatted_message += f"\n\n{key}: `{value}`\n\n"
        if alerting_metadata:
            for key, value in alerting_metadata.items():
                formatted_message += f"\n\n*Alerting Metadata*: \n{key}: `{value}`\n\n"
        if _proxy_base_url is not None:
            formatted_message += f"\n\nProxy URL: `{_proxy_base_url}`"
        return formatted_message

    async def _enqueue_slack_alert(
        self,
        formatted_message: str,
        message: str,
        level: Literal["Low", "Medium", "High"],
        alert_type: AlertType | AgentChangeAlertType,
        request_model: str | None,
        api_base: str | None,
        digest_group: str | None = None,
    ) -> None:
        from datetime import datetime

        slack_webhook_url: Final = self._slack_webhook_url(alert_type)
        if slack_webhook_url is None:
            verbose_proxy_logger.error(
                "Slack alerting is enabled but no Slack webhook URL is set. Dropping alert type=%s", alert_type
            )
            return
        # Check if digest mode is enabled for this alert type
        alert_type_name_str: Final = getattr(alert_type, "value", str(alert_type))
        _atc: Final = self.alert_type_config.get(alert_type_name_str)
        if _atc is not None and _atc.digest:
            digest_api_base: Final = mask_api_base_credentials(api_base or "")
            digest_key: Final = f"{alert_type_name_str}:{request_model or ''}:{api_base or ''}:{digest_group or ''}"
            async with self.digest_lock:
                now: Final = datetime.now()
                if digest_key in self.digest_buckets:
                    self.digest_buckets[digest_key]["count"] += 1
                    self.digest_buckets[digest_key]["last_time"] = now
                else:
                    self.digest_buckets[digest_key] = DigestEntry(
                        alert_type=alert_type_name_str,
                        request_model=request_model or "",
                        api_base=digest_api_base,
                        first_message=message,
                        level=level,
                        count=1,
                        start_time=now,
                        last_time=now,
                        webhook_url=slack_webhook_url,
                    )
            return  # Suppress immediate alert; will be emitted by _flush_digest_buckets

        self._queue_slack_text(slack_webhook_url, formatted_message, alert_type)

    def _queue_slack_text(self, urls: Sequence[str], text: str, alert_type: str) -> None:
        payload: Final[AlertText] = {"text": text}
        for url in (urls,) if isinstance(urls, str) else urls:
            self.log_queue.append(
                AlertQueueItem(
                    url=url, headers={"Content-type": "application/json"}, payload=payload, alert_type=alert_type
                )
            )

    def has_slack_webhook(self, alert_type: AlertType | AgentChangeAlertType) -> bool:
        return self._slack_webhook_url(alert_type) is not None

    def _slack_webhook_url(self, alert_type: AlertType | AgentChangeAlertType) -> str | list[str] | None:
        webhooks_by_type: Final = self.alert_to_webhook_url or {}
        stored: Final = webhooks_by_type.get(alert_type)  # pyright: ignore[reportArgumentType]  # str keys
        urls: Final = _usable_webhooks(stored)
        if urls:
            return urls[0] if len(urls) == 1 else list(urls)
        return self.default_webhook_url or os.getenv("SLACK_WEBHOOK_URL") or os.getenv("ALERTING_WEBHOOK_URL") or None

    def _enqueue_ms_teams_alert(self, formatted_message: str, alert_type: AlertType | AgentChangeAlertType) -> None:
        ms_teams_webhook_url: Final = get_ms_teams_webhook_url()
        if ms_teams_webhook_url is None:
            verbose_proxy_logger.error(
                "MS Teams alerting is enabled but MS_TEAMS_WEBHOOK_URL is not set. Dropping alert type=%s",
                alert_type,
            )
            return
        payload: Final[AlertText] = {"text": formatted_message}
        item: Final[AlertQueueItem] = {
            "url": ms_teams_webhook_url,
            "headers": MS_TEAMS_ALERT_HEADERS,
            "payload": payload,
            "alert_type": alert_type,
            "format": MS_TEAMS_ALERTING_DESTINATION,
        }
        self.log_queue.append(item)

    async def async_send_batch(self) -> None:
        await asyncio.gather(
            *(
                send_to_webhook(slackAlertingInstance=self, item=entry.item, count=entry.count)
                for entry in squash_payloads(self.log_queue)
            )
        )

    async def flush_queue(self) -> None:
        await asyncio.gather(
            super().flush_queue(),
            self._budget_digests.flush(
                self._budget_webhooks(), self._post_budget_digest, self.alerting_args.budget_alert_ttl
            ),
        )

    async def _post_budget_digest(self, url: str, text: str) -> DeliveryOutcome:
        try:
            return await self._post_budget_alert(
                url, {"Content-type": "application/json"}, json.dumps({"text": text}), text
            )
        except httpx.HTTPStatusError as exc:
            status: Final = exc.response.status_code
            if status == 429:
                return RateLimited.from_headers(exc.response.headers)
            if status == 408 or status >= 500:
                return "failed"
            verbose_proxy_logger.warning("Dropping budget digest after permanent Slack HTTP %s rejection", status)
            return "rejected"

    async def _flush_digest_buckets(self):
        """Flush any digest buckets whose interval has expired.

        For each expired bucket, formats a digest summary message and
        appends it to the log_queue for delivery via the normal batching path.
        """
        from datetime import datetime

        now: Final = datetime.now()
        flushed_keys: Final[list[str]] = []

        async with self.digest_lock:
            for key, entry in self.digest_buckets.items():
                alert_type_name = entry["alert_type"]
                _atc = self.alert_type_config.get(alert_type_name)
                if _atc is None:
                    continue
                elapsed = (now - entry["start_time"]).total_seconds()
                if elapsed < _atc.digest_interval:
                    continue

                self._queue_slack_text(
                    entry["webhook_url"],
                    _digest_text(
                        alert_type_name,
                        entry["level"],
                        entry["start_time"],
                        entry["first_message"],
                        end=entry["last_time"],
                        count=entry["count"],
                    ),
                    alert_type_name,
                )
                flushed_keys.append(key)

            for key in flushed_keys:
                del self.digest_buckets[key]

    async def periodic_flush(self):
        """Override base periodic_flush to also flush digest buckets."""
        while True:
            await asyncio.sleep(self.flush_interval)
            try:
                await self._flush_digest_buckets()
            except Exception as e:
                verbose_proxy_logger.debug("Error flushing digest buckets: %s", e)
            await self.flush_queue()

    async def async_log_success_event(
        self, kwargs, response_obj: object, start_time: datetime.datetime, end_time: datetime.datetime
    ):
        """Log deployment latency"""
        try:
            if "daily_reports" in self.alert_types:
                litellm_params: Final = kwargs.get("litellm_params", {}) or {}
                model_info: Final = litellm_params.get("model_info", {}) or {}
                model_id: Final = model_info.get("id", "") or ""
                response_s: Final[timedelta] = end_time - start_time

                final_value = response_s

                if isinstance(response_obj, litellm.ModelResponse) and (
                    hasattr(response_obj, "usage")
                    and response_obj.usage is not None
                    and hasattr(response_obj.usage, "completion_tokens")
                ):
                    completion_tokens: Final = response_obj.usage.completion_tokens
                    if completion_tokens is not None and completion_tokens > 0:
                        final_value = float(response_s.total_seconds() / completion_tokens)
                if isinstance(final_value, timedelta):
                    final_value = final_value.total_seconds()

                await self.async_update_daily_reports(
                    DeploymentMetrics(
                        id=model_id,
                        failed_request=False,
                        latency_per_output_token=final_value,
                        updated_at=litellm.utils.get_utc_datetime(),
                    )
                )
        except Exception as e:
            verbose_proxy_logger.error(
                "[Non-Blocking Error] Slack Alerting: Got error in logging LLM deployment latency: %s", e
            )

    async def async_log_failure_event(self, kwargs, response_obj: object, start_time: object, end_time: object):
        """Log failure + deployment latency"""
        _litellm_params: Final = kwargs.get("litellm_params", {})
        _model_info: Final = _litellm_params.get("model_info", {}) or {}
        model_id: Final = _model_info.get("id", "")
        try:
            if "daily_reports" in self.alert_types and not is_answer_without_an_image(kwargs.get("exception")):
                try:
                    await self.async_update_daily_reports(
                        DeploymentMetrics(
                            id=model_id,
                            failed_request=True,
                            latency_per_output_token=None,
                            updated_at=litellm.utils.get_utc_datetime(),
                        )
                    )
                except Exception as e:
                    verbose_logger.debug("Exception raises -%s", e)

            if isinstance(kwargs.get("exception", ""), APIError):
                if "outage_alerts" in self.alert_types:
                    await self.outage_alerts(
                        exception=kwargs["exception"],
                        deployment_id=model_id,
                    )

                if "region_outage_alerts" in self.alert_types:
                    await self.region_outage_alerts(exception=kwargs["exception"], deployment_id=model_id)
        except Exception:
            pass

    async def _run_scheduler_helper(
        self,
        llm_router: Router,
        pod_lock_manager: "PodLockManager | None" = None,
    ) -> bool:
        """
        Returns:
        - True -> report sent
        - False -> report not sent
        """
        report_sent_bool = False

        with service_target(_DAILY_REPORT_TARGET):
            report_sent: Final = await self.internal_usage_cache.async_get_cache(
                key=SlackAlertingCacheKeys.report_sent_key.value,
                parent_otel_span=None,
            )  # None | float

        current_time: Final = time.time()

        if report_sent is None:
            with service_target(_DAILY_REPORT_TARGET):
                await self.internal_usage_cache.async_set_cache(
                    key=SlackAlertingCacheKeys.report_sent_key.value,
                    value=current_time,
                )
        elif isinstance(report_sent, float):
            # Check if current time - interval >= time last sent
            interval_seconds: Final = self.alerting_args.daily_report_frequency

            if current_time - report_sent >= interval_seconds:
                if (
                    pod_lock_manager is not None
                    and (
                        await pod_lock_manager.acquire_lock(
                            cronjob_id=SLACK_DAILY_REPORT_LOCK_ID, ttl=interval_seconds, allow_reentrant=False
                        )
                    )
                    is False
                ):
                    return False
                # Sneak in the reporting logic here
                await self.send_daily_reports(router=llm_router)
                # Also, don't forget to update the report_sent time after sending the report!
                with service_target(_DAILY_REPORT_TARGET):
                    await self.internal_usage_cache.async_set_cache(
                        key=SlackAlertingCacheKeys.report_sent_key.value,
                        value=current_time,
                    )
                report_sent_bool = True

        return report_sent_bool

    async def _run_scheduled_daily_report(
        self,
        llm_router: Router | None = None,
        pod_lock_manager: "PodLockManager | None" = None,
    ):
        """
        If 'daily_reports' enabled

        Ping redis cache every 5 minutes to check if we should send the report

        If yes -> call send_daily_report()
        """
        if llm_router is None or self.alert_types is None:
            return

        if "daily_reports" in self.alert_types:
            while True:
                await self._run_scheduler_helper(llm_router=llm_router, pod_lock_manager=pod_lock_manager)
                interval = random.randint(
                    self.alerting_args.report_check_interval - 3,
                    self.alerting_args.report_check_interval + 3,
                )  # shuffle to prevent collisions
                await asyncio.sleep(interval)
        return

    async def send_weekly_spend_report(
        self,
        time_range: str = "7d",
    ):
        """
        Send a spend report for a configurable time range.

        Args:
            time_range: A string specifying the time range for the report, e.g., "1d", "7d", "30d"
        """
        if self.alerting is None or "spend_reports" not in self.alert_types:
            return

        try:
            from litellm.proxy.spend_tracking.spend_management_endpoints import (
                get_spend_report_for_time_range,
            )

            # Parse the time range
            days: Final = int(time_range[:-1])
            if time_range[-1].lower() != "d":
                raise ValueError("Time range must be specified in days, e.g., '7d'")

            todays_date: Final = datetime.datetime.now().date()
            start_date: Final = todays_date - datetime.timedelta(days=days)

            _event_cache_key: Final = (
                f"weekly_spend_report_sent_{start_date.strftime('%Y-%m-%d')}_{todays_date.strftime('%Y-%m-%d')}"
            )
            if await self.internal_usage_cache.async_get_cache(key=_event_cache_key):
                return

            _resp: Final = await get_spend_report_for_time_range(
                start_date=start_date.strftime("%Y-%m-%d"),
                end_date=todays_date.strftime("%Y-%m-%d"),
            )
            if _resp is None or _resp == ([], []):
                return

            spend_per_team, spend_per_tag = _resp

            _spend_message = f"*💸 Spend Report for `{start_date.strftime('%m-%d-%Y')} - {todays_date.strftime('%m-%d-%Y')}` ({days} days)*\n"

            if spend_per_team is not None:
                _spend_message += "\n*Team Spend Report:*\n"
                for spend in spend_per_team:
                    _team_spend = round(float_of(spend["total_spend"]), 4)
                    _spend_message += f"Team: `{spend['team_alias']}` | Spend: `${_team_spend}`\n"

            if spend_per_tag is not None:
                _spend_message += "\n*Tag Spend Report:*\n"
                for spend in spend_per_tag:
                    _tag_spend = round(float_of(spend["total_spend"]), 4)
                    _spend_message += f"Tag: `{spend['individual_request_tag']}` | Spend: `${_tag_spend}`\n"

            await self.send_alert(
                message=_spend_message,
                level="Low",
                alert_type=AlertType.spend_reports,
                alerting_metadata={},
            )

            await self.internal_usage_cache.async_set_cache(
                key=_event_cache_key,
                value="SENT",
                ttl=duration_in_seconds(time_range),
            )

        except ValueError as ve:
            verbose_proxy_logger.error("Invalid time range format: %s", ve)
        except Exception as e:
            verbose_proxy_logger.error("Error sending spend report: %s", e)

    async def send_monthly_spend_report(self):
        """ """
        try:
            from calendar import monthrange

            from litellm.proxy.spend_tracking.spend_management_endpoints import (
                get_spend_report_for_time_range,
            )

            todays_date: Final = datetime.datetime.now().date()
            first_day_of_month: Final = todays_date.replace(day=1)
            _, last_day_of_month = monthrange(todays_date.year, todays_date.month)
            last_day_of_month = first_day_of_month + datetime.timedelta(days=last_day_of_month - 1)

            _event_cache_key = f"monthly_spend_report_sent_{first_day_of_month.strftime('%Y-%m-%d')}_{last_day_of_month.strftime('%Y-%m-%d')}"
            if await self.internal_usage_cache.async_get_cache(key=_event_cache_key):
                return

            _resp: Final = await get_spend_report_for_time_range(
                start_date=first_day_of_month.strftime("%Y-%m-%d"),
                end_date=last_day_of_month.strftime("%Y-%m-%d"),
            )

            if _resp is None or _resp == ([], []):
                return

            monthly_spend_per_team, monthly_spend_per_tag = _resp

            _spend_message = f"*💸 Monthly Spend Report for `{first_day_of_month.strftime('%m-%d-%Y')} - {last_day_of_month.strftime('%m-%d-%Y')}` *\n"

            if monthly_spend_per_team is not None:
                _spend_message += "\n*Team Spend Report:*\n"
                for spend in monthly_spend_per_team:
                    _team_spend = spend["total_spend"]
                    _team_spend = float_of(_team_spend)
                    # round to 4 decimal places
                    _team_spend = round(_team_spend, 4)
                    _spend_message += f"Team: `{spend['team_alias']}` | Spend: `${_team_spend}`\n"

            if monthly_spend_per_tag is not None:
                _spend_message += "\n*Tag Spend Report:*\n"
                for spend in monthly_spend_per_tag:
                    _tag_spend = spend["total_spend"]
                    _tag_spend = float_of(_tag_spend)
                    # round to 4 decimal places
                    _tag_spend = round(_tag_spend, 4)
                    _spend_message += f"Tag: `{spend['individual_request_tag']}` | Spend: `${_tag_spend}`\n"

            await self.send_alert(
                message=_spend_message,
                level="Low",
                alert_type=AlertType.spend_reports,
                alerting_metadata={},
            )

            await self.internal_usage_cache.async_set_cache(
                key=_event_cache_key,
                value="SENT",
                ttl=(30 * HOURS_IN_A_DAY * 60 * 60),  # 1 month
            )

        except Exception as e:
            verbose_proxy_logger.exception("Error sending weekly spend report %s", e)

    async def send_user_spend_alerts(self, prisma_client: "PrismaClient | None" = None) -> None:
        """Check per-user daily/monthly spend thresholds and spend anomalies, alerting once per user per period."""
        if self.alerting is None or "slack" not in self.alerting:
            return

        thresholds_enabled: Final = AlertType.user_spend_thresholds in self.alert_types
        anomalies_enabled: Final = AlertType.user_spend_anomalies in self.alert_types
        if not thresholds_enabled and not anomalies_enabled:
            return

        from litellm.proxy.proxy_server import prisma_client as global_prisma_client

        client: Final = prisma_client if prisma_client is not None else global_prisma_client
        if client is None:
            return

        from litellm.integrations.SlackAlerting.user_spend_alerts import (
            evaluate_user_spend,
            fetch_user_spend_rows,
        )

        try:
            today: Final = datetime.datetime.now(datetime.timezone.utc).date()
            rows: Final = await fetch_user_spend_rows(
                prisma_client=client,
                today=today,
                baseline_days=self.alerting_args.spend_anomaly_baseline_days,
            )
            all_events: Final = tuple(
                event
                for row in rows
                for event in evaluate_user_spend(
                    row=row,
                    args=self.alerting_args,
                    today=today,
                    thresholds_enabled=thresholds_enabled,
                    anomalies_enabled=anomalies_enabled,
                )
            )
            cached_flags: Final = await asyncio.gather(
                *(self.internal_usage_cache.async_get_cache(key=event.cache_key) for event in all_events)
            )
            new_events: Final = tuple(event for event, cached in zip(all_events, cached_flags) if not cached)
            for alert_type in (AlertType.user_spend_thresholds, AlertType.user_spend_anomalies):
                typed_events = tuple(event for event in new_events if event.alert_type == alert_type)
                if not typed_events:
                    continue
                await self.send_alert(
                    message="\n\n".join(event.message for event in typed_events),
                    level="High",
                    alert_type=alert_type,
                    alerting_metadata={},
                )
                for event in typed_events:
                    await self.internal_usage_cache.async_set_cache(
                        key=event.cache_key,
                        value="SENT",
                        ttl=event.cache_ttl,
                    )
        except Exception as e:  # noqa: BLE001  # background job must not crash the scheduler
            verbose_proxy_logger.exception("Error sending user spend alerts: %s", e)

    async def send_fallback_stats_from_prometheus(self):
        """
        Helper to send fallback statistics from prometheus server -> to slack

        This runs once per day and sends an overview of all the fallback statistics
        """
        try:
            from litellm.integrations.prometheus_helpers.prometheus_api import (
                get_fallback_metric_from_prometheus,
            )

            # call prometheuslogger.
            falllback_success_info_prometheus: Final = await get_fallback_metric_from_prometheus()

            fallback_message: Final = f"*Fallback Statistics:*\n{falllback_success_info_prometheus}"

            await self.send_alert(
                message=fallback_message,
                level="Low",
                alert_type=AlertType.fallback_reports,
                alerting_metadata={},
            )

        except Exception as e:
            verbose_proxy_logger.error("Error sending weekly spend report %s", e)

    async def send_virtual_key_event_slack(
        self,
        key_event: VirtualKeyEvent,
        alert_type: AlertType,
        event_name: str,
    ):
        """
        Handles sending Virtual Key related alerts

        Example:
        - New Virtual Key Created
        - Internal User Updated
        - Team Created, Updated, Deleted
        """
        try:
            message = f"`{event_name}`\n"

            key_event_dict: Final[dict[str, object]] = key_event.model_dump()

            # Add Created by information first
            message += "*Action Done by:*\n"
            for key, value in key_event_dict.items():
                if "created_by" in key:
                    message += f"{key}: `{value}`\n"

            # Add args sent to function in the alert
            message += "\n*Arguments passed:*\n"
            request_kwargs: Final = key_event.request_kwargs
            for key, value in request_kwargs.items():
                if key == "user_api_key_dict":
                    continue
                message += f"{key}: `{value}`\n"

            await self.send_alert(
                message=redact_string(message),
                level="High",
                alert_type=alert_type,
                alerting_metadata={},
            )

        except Exception as e:
            verbose_proxy_logger.error("Error sending send_virtual_key_event_slack %s", e)

    async def _request_is_completed(self, request_data: Mapping[str, object] | None) -> bool:
        """
        Returns True if the request is completed - either as a success or failure
        """
        if request_data is None:
            return False

        if request_data.get("litellm_status", "") != "success" and request_data.get("litellm_status", "") != "fail":
            ## CHECK IF CACHE IS UPDATED
            litellm_call_id: Final = request_data.get("litellm_call_id", "")
            status: Final[str | None] = await self.internal_usage_cache.async_get_cache(
                key=f"request_status:{litellm_call_id}", local_only=True
            )
            if status is not None and (status == "success" or status == "fail"):
                return True
        return False
