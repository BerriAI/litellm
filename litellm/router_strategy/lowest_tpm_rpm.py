#### What this does ####
#   identifies lowest tpm deployment
import traceback
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from litellm import token_counter
from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.router_utils.batch_utils import is_batch_retrieve_call_type
from litellm.router_utils.router_callbacks.track_deployment_metrics import (
    billed_deployment_tokens,
    failure_counted_by_the_async_hook,
)
from litellm.types.utils import LiteLLMPydanticObjectBase
from litellm.utils import print_verbose


class RoutingArgs(LiteLLMPydanticObjectBase):
    ttl: int = 1 * 60  # 1min (RPM/TPM expire key)


def _with_added(counts: object, deployment_id: str, amount: int) -> Mapping[str, object]:
    current: Final = as_str_mapping(counts) or {}
    previous: Final = current.get(deployment_id, 0)
    return {**current, deployment_id: (previous if isinstance(previous, (int, float)) else 0) + amount}


def _cached(cache: DualCache, key: str) -> object:
    return cache.get_cache(key=key)


async def _async_cached(cache: DualCache, key: str) -> object:
    return await cache.async_get_cache(key=key)


def _usage_keys(model_group: str) -> tuple[str, str]:
    current_minute: Final = datetime.now().strftime("%H-%M")
    return f"{model_group}:tpm:{current_minute}", f"{model_group}:rpm:{current_minute}"


class LowestTPMLoggingHandler(CustomLogger):
    test_flag: bool = False
    logged_success: int = 0
    logged_failure: int = 0
    default_cache_time_seconds: int = 1 * 60 * 60  # 1 hour

    def __init__(self, router_cache: DualCache, routing_args: dict = {}):
        self.router_cache = router_cache
        self.routing_args = RoutingArgs(**routing_args)

    @with_service_target("router_usage")
    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            """
            Update TPM/RPM usage on success
            """
            if "litellm_params" not in kwargs or kwargs["litellm_params"] is None:
                return
            if kwargs["litellm_params"].get("metadata") is None:
                pass
            else:
                model_group: Final = kwargs["litellm_params"]["metadata"].get("model_group", None)

                id = kwargs["litellm_params"].get("model_info", {}).get("id", None)
                if model_group is None or id is None:
                    return
                elif isinstance(id, int):
                    id = str(id)

                total_tokens: Final = response_obj["usage"]["total_tokens"]
                if not isinstance(total_tokens, int):
                    return

                self._count_usage(f"{model_group}", f"{id}", total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_router_logger.error(
                "litellm.router_strategy.lowest_tpm_rpm.py::async_log_success_event(): Exception occured - %s", e
            )
            verbose_router_logger.debug(traceback.format_exc())

    @with_service_target("router_usage")
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            """
            Update TPM/RPM usage on success
            """
            if "litellm_params" not in kwargs or kwargs["litellm_params"] is None:
                return
            if kwargs["litellm_params"].get("metadata") is None:
                pass
            else:
                model_group: Final = kwargs["litellm_params"]["metadata"].get("model_group", None)

                model_info: Final = kwargs["litellm_params"].get("model_info")
                id = None
                if model_info is not None and isinstance(model_info, dict):
                    id = model_info.get("id", None)
                if model_group is None or id is None:
                    return
                elif isinstance(id, int):
                    id = str(id)

                if "usage" not in response_obj:
                    return
                total_tokens: Final = response_obj["usage"]["total_tokens"]
                if not isinstance(total_tokens, int):
                    return

                await self._async_count_usage(f"{model_group}", f"{id}", total_tokens)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_router_logger.exception(
                "litellm.router_strategy.lowest_tpm_rpm.py::async_log_success_event(): Exception occured - %s", e
            )
            verbose_router_logger.debug(traceback.format_exc())

    @with_service_target("router_usage")
    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if failure_counted_by_the_async_hook(kwargs):
            return
        billed: Final = billed_deployment_tokens(kwargs)
        if billed is None or billed.model_group is None:
            return
        self._count_usage(billed.model_group, billed.deployment_id, billed.tokens)

    @with_service_target("router_usage")
    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        billed: Final = billed_deployment_tokens(kwargs)
        if billed is None or billed.model_group is None:
            return
        await self._async_count_usage(billed.model_group, billed.deployment_id, billed.tokens)

    def _count_usage(self, model_group: str, deployment_id: str, tokens: int) -> None:
        tpm_key, rpm_key = _usage_keys(model_group)
        self.router_cache.set_cache(
            key=tpm_key,
            value=_with_added(_cached(self.router_cache, tpm_key), deployment_id, tokens),
            ttl=self.routing_args.ttl,
        )
        self.router_cache.set_cache(
            key=rpm_key,
            value=_with_added(_cached(self.router_cache, rpm_key), deployment_id, 1),
            ttl=self.routing_args.ttl,
        )

    async def _async_count_usage(self, model_group: str, deployment_id: str, tokens: int) -> None:
        tpm_key, rpm_key = _usage_keys(model_group)
        await self.router_cache.async_set_cache(
            key=tpm_key,
            value=_with_added(await _async_cached(self.router_cache, tpm_key), deployment_id, tokens),
            ttl=self.routing_args.ttl,
        )
        await self.router_cache.async_set_cache(
            key=rpm_key,
            value=_with_added(await _async_cached(self.router_cache, rpm_key), deployment_id, 1),
            ttl=self.routing_args.ttl,
        )

    @with_service_target("router_usage")
    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: list,
        messages: list[dict[str, str]] | None = None,
        input: str | list | None = None,
    ):
        """
        Returns a deployment with the lowest TPM/RPM usage.
        """
        # get list of potential deployments
        verbose_router_logger.debug(
            "get_available_deployments - Usage Based. model_group: %s, healthy_deployments: %s",
            model_group,
            healthy_deployments,
        )
        current_minute: Final = datetime.now().strftime("%H-%M")
        tpm_key: Final = f"{model_group}:tpm:{current_minute}"
        rpm_key: Final = f"{model_group}:rpm:{current_minute}"

        tpm_dict = self.router_cache.get_cache(key=tpm_key)
        rpm_dict: Final = self.router_cache.get_cache(key=rpm_key)

        verbose_router_logger.debug("tpm_key=%s, tpm_dict: %s, rpm_dict: %s", tpm_key, tpm_dict, rpm_dict)
        try:
            input_tokens = token_counter(messages=messages, text=input)
        except Exception:
            input_tokens = 0
        verbose_router_logger.debug("input_tokens=%s", input_tokens)
        # -----------------------
        # Find lowest used model
        # ----------------------
        lowest_tpm = float("inf")

        if tpm_dict is None:  # base case - none of the deployments have been used
            # initialize a tpm dict with {model_id: 0}
            tpm_dict = {}
            for deployment in healthy_deployments:
                tpm_dict[deployment["model_info"]["id"]] = 0
        else:
            for d in healthy_deployments:
                ## if healthy deployment not yet used
                if d["model_info"]["id"] not in tpm_dict:
                    tpm_dict[d["model_info"]["id"]] = 0

        all_deployments: Final = tpm_dict

        deployment = None
        for item, item_tpm in all_deployments.items():
            ## get the item from model list
            _deployment = None
            for m in healthy_deployments:
                if item == m["model_info"]["id"]:
                    _deployment = m

            if _deployment is None:
                continue  # skip to next one

            _deployment_tpm = None
            if _deployment_tpm is None:
                _deployment_tpm = _deployment.get("tpm")
            if _deployment_tpm is None:
                _deployment_tpm = _deployment.get("litellm_params", {}).get("tpm")
            if _deployment_tpm is None:
                _deployment_tpm = _deployment.get("model_info", {}).get("tpm")
            if _deployment_tpm is None:
                _deployment_tpm = float("inf")

            _deployment_rpm = None
            if _deployment_rpm is None:
                _deployment_rpm = _deployment.get("rpm")
            if _deployment_rpm is None:
                _deployment_rpm = _deployment.get("litellm_params", {}).get("rpm")
            if _deployment_rpm is None:
                _deployment_rpm = _deployment.get("model_info", {}).get("rpm")
            if _deployment_rpm is None:
                _deployment_rpm = float("inf")

            if (
                item_tpm + input_tokens > _deployment_tpm
                or (rpm_dict is not None and item in rpm_dict)
                and (rpm_dict[item] + 1 >= _deployment_rpm)
            ):
                continue
            elif item_tpm < lowest_tpm:
                lowest_tpm = item_tpm
                deployment = _deployment
        print_verbose("returning picked lowest tpm/rpm deployment.")
        return deployment
