#### What this does ####
#   identifies lowest tpm deployment
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Final

from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.litellm_core_utils.core_helpers import require_get, subscript
from litellm.litellm_core_utils.token_counter import deployment_input_tokens, deployment_input_tokens_async
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET
from litellm.router_strategy.lowest_tpm_rpm_v2 import deployment_tpm_limit
from litellm.types.utils import LiteLLMPydanticObjectBase
from litellm.utils import print_verbose


class RoutingArgs(LiteLLMPydanticObjectBase):
    ttl: int = 1 * 60  # 1min (RPM/TPM expire key)


class LowestTPMLoggingHandler(CustomLogger):
    test_flag: bool = False
    logged_success: int = 0
    logged_failure: int = 0
    default_cache_time_seconds: int = 1 * 60 * 60  # 1 hour

    def __init__(self, router_cache: DualCache, routing_args: Mapping[str, object] = {}):
        self.router_cache = router_cache
        self.routing_args = RoutingArgs.model_validate(routing_args)

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj, start_time: object, end_time: object
    ) -> None:
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            """
            Update TPM/RPM usage on success
            """
            if "litellm_params" not in kwargs or kwargs["litellm_params"] is None:
                return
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

                total_tokens: Final = response_obj["usage"]["total_tokens"]

                # ------------
                # Setup values
                # ------------
                current_minute: Final = datetime.now().strftime("%H-%M")
                tpm_key: Final = f"{model_group}:tpm:{current_minute}"
                rpm_key: Final = f"{model_group}:rpm:{current_minute}"

                # ------------
                # Update usage
                # ------------

                ## TPM
                request_count_dict = self.router_cache.get_cache(key=tpm_key) or {}
                request_count_dict[id] = request_count_dict.get(id, 0) + total_tokens

                self.router_cache.set_cache(key=tpm_key, value=request_count_dict, ttl=self.routing_args.ttl)

                ## RPM
                request_count_dict = self.router_cache.get_cache(key=rpm_key) or {}
                request_count_dict[id] = request_count_dict.get(id, 0) + 1

                self.router_cache.set_cache(key=rpm_key, value=request_count_dict, ttl=self.routing_args.ttl)

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_router_logger.error(
                "litellm.router_strategy.lowest_tpm_rpm.py::async_log_success_event(): Exception occured - %s", e
            )
            verbose_router_logger.debug(traceback.format_exc())

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj, start_time: object, end_time: object
    ) -> None:
        if is_batch_retrieve_call_type(kwargs.get("call_type")):
            return
        try:
            """
            Update TPM/RPM usage on success
            """
            if "litellm_params" not in kwargs or kwargs["litellm_params"] is None:
                return
            litellm_params: Final = kwargs["litellm_params"]
            if require_get(litellm_params).get("metadata") is None:
                pass
            else:
                model_group: Final = require_get(subscript(litellm_params, "metadata")).get("model_group", None)

                model_info: Final = require_get(litellm_params).get("model_info")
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

                # ------------
                # Setup values
                # ------------
                current_minute: Final = datetime.now().strftime("%H-%M")
                tpm_key: Final = f"{model_group}:tpm:{current_minute}"
                rpm_key: Final = f"{model_group}:rpm:{current_minute}"

                # ------------
                # Update usage
                # ------------
                # update cache

                ## TPM
                request_count_dict = await self.router_cache.async_get_cache(key=tpm_key) or {}
                request_count_dict[id] = request_count_dict.get(id, 0) + total_tokens

                await self.router_cache.async_set_cache(
                    key=tpm_key, value=request_count_dict, ttl=self.routing_args.ttl
                )

                ## RPM
                request_count_dict = await self.router_cache.async_get_cache(key=rpm_key) or {}
                request_count_dict[id] = request_count_dict.get(id, 0) + 1

                await self.router_cache.async_set_cache(
                    key=rpm_key, value=request_count_dict, ttl=self.routing_args.ttl
                )

                ### TESTING ###
                if self.test_flag:
                    self.logged_success += 1
        except Exception as e:
            verbose_router_logger.exception(
                "litellm.router_strategy.lowest_tpm_rpm.py::async_log_success_event(): Exception occured - %s", e
            )
            verbose_router_logger.debug(traceback.format_exc())

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        messages: Sequence[Mapping[str, str]] | None = None,
        input: str | list[str] | None = None,  # mutable-ok: litellm.token_counter only takes text as list[str]
    ) -> object:
        return self._get_available_deployments(
            model_group,
            list(healthy_deployments),
            await deployment_input_tokens_async(messages, input, healthy_deployments),
        )

    @with_service_target(ROUTER_USAGE_TARGET)
    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        messages: Sequence[Mapping[str, str]] | None = None,
        input: str | list[str] | None = None,  # mutable-ok: litellm.token_counter only takes text as list[str]
    ) -> object:
        """
        Returns a deployment with the lowest TPM/RPM usage.
        """
        return self._get_available_deployments(
            model_group, list(healthy_deployments), deployment_input_tokens(messages, input, healthy_deployments)
        )

    def _get_available_deployments(
        self, model_group: str, healthy_deployments: list, input_tokens: Callable[[object], int]
    ) -> object:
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
        deployments_by_id: Final = {m["model_info"]["id"]: m for m in healthy_deployments}  # pyright: ignore[reportUnknownVariableType]  # untyped deployment dicts
        for item, item_tpm in all_deployments.items():
            _deployment = deployments_by_id.get(item)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]  # untyped deployment dicts

            if _deployment is None:
                continue  # skip to next one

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
                item_tpm + input_tokens(_deployment) > deployment_tpm_limit(_deployment)
                or (rpm_dict is not None and item in rpm_dict)
                and (rpm_dict[item] + 1 >= _deployment_rpm)
            ):
                continue
            elif item_tpm < lowest_tpm:
                lowest_tpm = item_tpm
                deployment = _deployment
        print_verbose("returning picked lowest tpm/rpm deployment.")
        return deployment
