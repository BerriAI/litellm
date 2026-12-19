#### What this does ####
#   picks based on response time (for streaming, this is time to first token)
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import litellm
from litellm import ModelResponse, verbose_logger
from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.litellm_core_utils.core_helpers import as_str_mapping, require_get, subscript
from litellm.litellm_core_utils.deployment_pricing import deployment_pricing_models, str_keyed
from litellm.litellm_core_utils.token_counter import deployment_input_tokens_async
from litellm.llms.gemini.empty_image_response import is_answer_without_an_image
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import response_tpm_tokens
from litellm.router_utils.router_callbacks.track_deployment_metrics import billed_deployment_tokens


def _deployment_cost_map_rates(deployment: object) -> tuple[float | None, float | None]:
    """Input and output per-token prices from the first cost-map row among the deployment's
    pricing models that carries one; (None, None) when no row does, so the caller falls back to
    its unmapped default."""
    rows: Final = (str_keyed(_cost_map().get(model)) for model in deployment_pricing_models(deployment))
    row: Final = next((row for row in rows if _declares_token_price(row)), None)
    if row is None:
        return None, None
    return _as_rate(row.get("input_cost_per_token")), _as_rate(row.get("output_cost_per_token"))


def _cost_map() -> Mapping[str, object]:
    return litellm.model_cost


def _declares_token_price(row: Mapping[str, object]) -> bool:
    return row.get("input_cost_per_token") is not None or row.get("output_cost_per_token") is not None


def _as_rate(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _as_count(value: object) -> int | float:
    return value if isinstance(value, (int, float)) else 0


def _with_minute_usage(cost_map: object, deployment_id: str, minute: str, tokens: int) -> Mapping[str, object]:
    deployments: Final = as_str_mapping(cost_map) or {}
    minutes: Final = as_str_mapping(deployments.get(deployment_id)) or {}
    usage: Final = as_str_mapping(minutes.get(minute)) or {}
    return {
        **deployments,
        deployment_id: {
            **minutes,
            minute: {**usage, "tpm": _as_count(usage.get("tpm")) + tokens, "rpm": _as_count(usage.get("rpm")) + 1},
        },
    }


def _cached(cache: DualCache, key: str) -> object:
    return cache.get_cache(key=key)


async def _async_cached(cache: DualCache, key: str) -> object:
    return await cache.async_get_cache(key=key)


def _precise_minute() -> str:
    return datetime.now().strftime("%Y-%m-%d-%H-%M")


class LowestCostLoggingHandler(CustomLogger):
    test_flag: bool = False
    logged_success: int = 0
    logged_failure: int = 0

    def __init__(self, router_cache: DualCache, routing_args: Mapping[str, object] = {}):
        self.router_cache = router_cache

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ):
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            """
            Update usage on success
            """
            litellm_params: Final = kwargs["litellm_params"]
            if require_get(litellm_params).get("metadata") is None:
                pass
            else:
                model_group: Final = require_get(subscript(litellm_params, "metadata")).get("model_group", None)

                id = require_get(require_get(litellm_params).get("model_info", {})).get("id", None)
                if model_group is None or id is None:
                    return
                elif isinstance(id, int):
                    id = str(id)

                total_tokens = 0

                if isinstance(response_obj, ModelResponse):
                    _usage: Final = getattr(response_obj, "usage", None)
                    if _usage is not None and isinstance(_usage, litellm.Usage):
                        total_tokens = response_tpm_tokens(kwargs, response_obj, _usage.total_tokens)

                self._count_usage(str(model_group), str(id), total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_logger.exception(
                "litellm.router_strategy.lowest_cost.py::log_success_event(): Exception occured - %s", e
            )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ):
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            """
            Update cost usage on success
            """
            litellm_params: Final = kwargs["litellm_params"]
            if require_get(litellm_params).get("metadata") is None:
                pass
            else:
                model_group: Final = require_get(subscript(litellm_params, "metadata")).get("model_group", None)

                id = require_get(require_get(litellm_params).get("model_info", {})).get("id", None)
                if model_group is None or id is None:
                    return
                elif isinstance(id, int):
                    id = str(id)

                total_tokens = 0

                if isinstance(response_obj, ModelResponse):
                    _usage: Final = getattr(response_obj, "usage", None)
                    if _usage is not None and isinstance(_usage, litellm.Usage):
                        total_tokens = response_tpm_tokens(kwargs, response_obj, _usage.total_tokens)

                await self._async_count_usage(str(model_group), str(id), total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )

    def logs_failed_attempt(self, exception: BaseException) -> bool:
        return is_answer_without_an_image(exception)

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        billed: Final = billed_deployment_tokens(kwargs)
        if billed is None or billed.model_group is None:
            return
        self._count_usage(billed.model_group, billed.deployment_id, billed.tpm_tokens)

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        billed: Final = billed_deployment_tokens(kwargs)
        if billed is None or billed.model_group is None:
            return
        await self._async_count_usage(billed.model_group, billed.deployment_id, billed.tpm_tokens)

    def _count_usage(self, model_group: str, deployment_id: str, tokens: int) -> None:
        cost_key: Final = f"cost_map:{model_group}"
        cost_map: Final = _cached(self.router_cache, cost_key)
        self.router_cache.set_cache(
            key=cost_key, value=_with_minute_usage(cost_map, deployment_id, _precise_minute(), tokens)
        )

    async def _async_count_usage(self, model_group: str, deployment_id: str, tokens: int) -> None:
        cost_key: Final = f"cost_map:{model_group}"
        cost_map: Final = await _async_cached(self.router_cache, cost_key)
        await self.router_cache.async_set_cache(
            key=cost_key, value=_with_minute_usage(cost_map, deployment_id, _precise_minute(), tokens)
        )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: list,
        messages: list[dict[str, str]] | None = None,
        input: str | list[str] | None = None,
        request_kwargs: Mapping[str, object] | None = None,
    ):
        """
        Returns a deployment with the lowest cost
        """
        cost_key: Final = f"cost_map:{model_group}"

        request_count_dict: Final = await self.router_cache.async_get_cache(key=cost_key) or {}

        # -----------------------
        # Find lowest used model
        # ----------------------
        float("inf")

        current_date: Final = datetime.now().strftime("%Y-%m-%d")
        current_hour: Final = datetime.now().strftime("%H")
        current_minute: Final = datetime.now().strftime("%M")
        precise_minute: Final = f"{current_date}-{current_hour}-{current_minute}"

        if request_count_dict is None:  # base case
            return

        all_deployments: Final = request_count_dict
        for d in healthy_deployments:
            ## if healthy deployment not yet used
            if d["model_info"]["id"] not in all_deployments:
                all_deployments[d["model_info"]["id"]] = {
                    precise_minute: {"tpm": 0, "rpm": 0},
                }

        input_tokens: Final = await deployment_input_tokens_async(messages, input, healthy_deployments)

        # randomly sample from all_deployments, incase all deployments have latency=0.0
        _items: Final = all_deployments.items()

        ### GET AVAILABLE DEPLOYMENTS ### filter out any deployments > tpm/rpm limits
        potential_deployments = []
        _cost_per_deployment: Final = {}
        for item, item_map in all_deployments.items():
            ## get the item from model list
            _deployment = None
            for m in healthy_deployments:
                if item == m["model_info"]["id"]:
                    _deployment = m

            if _deployment is None:
                continue  # skip to next one

            _deployment_tpm = (
                _deployment.get("tpm", None)
                or _deployment.get("litellm_params", {}).get("tpm", None)
                or _deployment.get("model_info", {}).get("tpm", None)
                or float("inf")
            )

            _deployment_rpm = (
                _deployment.get("rpm", None)
                or _deployment.get("litellm_params", {}).get("rpm", None)
                or _deployment.get("model_info", {}).get("rpm", None)
                or float("inf")
            )
            deployment_view: object = _deployment
            map_input_cost, map_output_cost = _deployment_cost_map_rates(deployment_view)

            # check if user provided input_cost_per_token and output_cost_per_token in litellm_params
            item_input_cost = None
            item_output_cost = None
            if _deployment.get("litellm_params", {}).get("input_cost_per_token", None):
                item_input_cost = _deployment.get("litellm_params", {}).get("input_cost_per_token")

            if _deployment.get("litellm_params", {}).get("output_cost_per_token", None):
                item_output_cost = _deployment.get("litellm_params", {}).get("output_cost_per_token")

            if item_input_cost is None:
                item_input_cost = map_input_cost if map_input_cost is not None else 5.0

            if item_output_cost is None:
                item_output_cost = map_output_cost if map_output_cost is not None else 5.0

            # if litellm["model"] is not in model_cost map -> use item_cost = $10

            item_cost = item_input_cost + item_output_cost

            item_rpm = item_map.get(precise_minute, {}).get("rpm", 0)
            item_tpm = item_map.get(precise_minute, {}).get("tpm", 0)

            verbose_router_logger.debug(
                "item_cost: %s, item_tpm: %s, item_rpm: %s, model_id: %s",
                item_cost,
                item_tpm,
                item_rpm,
                _deployment.get("model_info", {}).get("id"),
            )

            # -------------- #
            # Debugging Logic
            # -------------- #
            # We use _cost_per_deployment to log to langfuse, slack - this is not used to make a decision on routing
            # this helps a user to debug why the router picked a specfic deployment      #
            _deployment_api_base = _deployment.get("litellm_params", {}).get("api_base", "")
            if _deployment_api_base is not None:
                _cost_per_deployment[_deployment_api_base] = item_cost
            # -------------- #
            # End of Debugging Logic
            # -------------- #

            if (
                item_tpm + input_tokens(_deployment) > _deployment_tpm or item_rpm + 1 > _deployment_rpm
            ):  # if user passed in tpm / rpm in the model_list
                continue
            else:
                potential_deployments.append((_deployment, item_cost))

        if len(potential_deployments) == 0:
            return None

        potential_deployments = sorted(potential_deployments, key=lambda x: x[1])

        selected_deployment: Final = potential_deployments[0][0]
        return selected_deployment
