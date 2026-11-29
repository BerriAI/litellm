#### What this does ####
#   picks based on response time (for streaming, this is time to first token)
from collections.abc import Mapping
from datetime import datetime
from functools import partial
from typing import Final

import litellm
from litellm import ModelResponse, verbose_logger
from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.litellm_core_utils.core_helpers import require_get, subscript
from litellm.litellm_core_utils.deployment_pricing import (
    deployment_backend_models,
    deployment_pricing_models,
    str_keyed,
)
from litellm.litellm_core_utils.deployment_pricing_currency import pricing_source
from litellm.litellm_core_utils.token_counter import embedding_aware_token_count
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET


def _deployment_cost_map_rates(deployment: object) -> tuple[float | None, float | None]:
    """Input and output per-token prices from the first cost-map row among the deployment's
    pricing models that carries one; (None, None) when no row does, so the caller falls back to
    its unmapped default."""
    rows: Final = (str_keyed(_cost_map().get(model)) for model in deployment_pricing_models(deployment))
    row: Final = next((row for row in rows if _declares_token_price(row)), None)
    if row is None:
        return None, None
    return _as_rate(row.get("input_cost_per_token")), _as_rate(row.get("output_cost_per_token"))


def _deployment_rates(deployment: object) -> tuple[float | None, float | None, tuple[float, float] | None]:
    """The deployment's cost-map rates, and its USD prices when they carry a currency record."""
    map_rates: Final = _deployment_cost_map_rates(deployment)
    return map_rates[0], map_rates[1], _currency_priced_rates(deployment, map_rates)


def _currency_priced_rates(
    deployment: object, map_rates: tuple[float | None, float | None]
) -> tuple[float, float] | None:
    """Input and output USD prices of a deployment whose prices carry a currency record: litellm_params, then
    model_info, then the cost map, with 0 a price like any other. None for any other deployment, which keeps the
    ranking it always had."""
    view: Final = str_keyed(deployment)
    info: Final = str_keyed(view.get("model_info"))
    if pricing_source(info) is None:
        return None
    params: Final = str_keyed(view.get("litellm_params"))
    rates: Final = tuple(
        next(
            (rate for rate in (_as_rate(params.get(field)), _as_rate(info.get(field)), map_rate) if rate is not None),
            5.0,
        )
        for field, map_rate in zip(("input_cost_per_token", "output_cost_per_token"), map_rates, strict=True)
    )
    return rates[0], rates[1]


def _cost_map() -> Mapping[str, object]:
    return litellm.model_cost


def _declares_token_price(row: Mapping[str, object]) -> bool:
    return row.get("input_cost_per_token") is not None or row.get("output_cost_per_token") is not None


def _as_rate(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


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

                # ------------
                # Setup values
                # ------------
                """
                {
                    cost_map:{model_group}: {
                        id: {
                            f"{date:hour:minute}" : {"tpm": 34, "rpm": 3}
                        }
                    }
                }
                """
                current_date: Final = datetime.now().strftime("%Y-%m-%d")
                current_hour: Final = datetime.now().strftime("%H")
                current_minute: Final = datetime.now().strftime("%M")
                precise_minute: Final = f"{current_date}-{current_hour}-{current_minute}"
                cost_key: Final = f"cost_map:{model_group}"

                total_tokens = 0

                if isinstance(response_obj, ModelResponse):
                    _usage: Final = getattr(response_obj, "usage", None)
                    if _usage is not None and isinstance(_usage, litellm.Usage):
                        total_tokens = _usage.total_tokens

                # ------------
                # Update usage
                # ------------

                request_count_dict: Final = self.router_cache.get_cache(key=cost_key) or {}

                # check local result first

                if id not in request_count_dict:
                    request_count_dict[id] = {}

                if precise_minute not in request_count_dict[id]:
                    request_count_dict[id][precise_minute] = {}

                ## TPM
                request_count_dict[id][precise_minute]["tpm"] = (
                    request_count_dict[id][precise_minute].get("tpm", 0) + total_tokens
                )

                ## RPM
                request_count_dict[id][precise_minute]["rpm"] = request_count_dict[id][precise_minute].get("rpm", 0) + 1

                self.router_cache.set_cache(key=cost_key, value=request_count_dict)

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

                # ------------
                # Setup values
                # ------------
                """
                {
                    cost_map:{model_group}: {
                        id: {
                            f"{date:hour:minute}" : {"tpm": 34, "rpm": 3}
                        }
                    }
                }
                """
                cost_key: Final = f"cost_map:{model_group}"

                current_date: Final = datetime.now().strftime("%Y-%m-%d")
                current_hour: Final = datetime.now().strftime("%H")
                current_minute: Final = datetime.now().strftime("%M")
                precise_minute: Final = f"{current_date}-{current_hour}-{current_minute}"

                total_tokens = 0

                if isinstance(response_obj, ModelResponse):
                    _usage: Final = getattr(response_obj, "usage", None)
                    if _usage is not None and isinstance(_usage, litellm.Usage):
                        total_tokens = _usage.total_tokens

                # ------------
                # Update usage
                # ------------

                request_count_dict: Final = await self.router_cache.async_get_cache(key=cost_key) or {}

                if id not in request_count_dict:
                    request_count_dict[id] = {}
                if precise_minute not in request_count_dict[id]:
                    request_count_dict[id][precise_minute] = {}

                ## TPM
                request_count_dict[id][precise_minute]["tpm"] = (
                    request_count_dict[id][precise_minute].get("tpm", 0) + total_tokens
                )

                ## RPM
                request_count_dict[id][precise_minute]["rpm"] = request_count_dict[id][precise_minute].get("rpm", 0) + 1

                await self.router_cache.async_set_cache(
                    key=cost_key, value=request_count_dict
                )  # reset map within window

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.prompt_injection_detection.py::async_pre_call_hook(): Exception occured - %s", e
            )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: list,
        messages: list[dict[str, str]] | None = None,
        input: str | list | None = None,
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

        try:
            input_tokens = embedding_aware_token_count(
                messages, input, partial(deployment_backend_models, healthy_deployments)
            )
        except Exception:
            input_tokens = 0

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
            map_input_cost, map_output_cost, currency_priced = _deployment_rates(deployment_view)

            # check if user provided input_cost_per_token and output_cost_per_token in litellm_params
            item_input_cost = None if currency_priced is None else currency_priced[0]
            item_output_cost = None if currency_priced is None else currency_priced[1]
            if currency_priced is None and _deployment.get("litellm_params", {}).get("input_cost_per_token", None):
                item_input_cost = _deployment.get("litellm_params", {}).get("input_cost_per_token")

            if currency_priced is None and _deployment.get("litellm_params", {}).get("output_cost_per_token", None):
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
                item_tpm + input_tokens > _deployment_tpm or item_rpm + 1 > _deployment_rpm
            ):  # if user passed in tpm / rpm in the model_list
                continue
            else:
                potential_deployments.append((_deployment, item_cost))

        if len(potential_deployments) == 0:
            return None

        potential_deployments = sorted(potential_deployments, key=lambda x: x[1])

        selected_deployment: Final = potential_deployments[0][0]
        return selected_deployment
