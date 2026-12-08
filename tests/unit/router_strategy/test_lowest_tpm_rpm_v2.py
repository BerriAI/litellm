#### What this tests ####
#    This tests the router's ability to pick deployment with lowest tpm using 'usage-based-routing-v2-v2'

import asyncio
import importlib
import os
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Final, Iterator

from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.utils import _invalidate_model_cost_lowercase_map
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

from unittest.mock import patch

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.router_strategy.lowest_tpm_rpm_v2 import (
    LowestTPMLoggingHandler_v2 as LowestTPMLoggingHandler,
)
from litellm.router_utils.router_callbacks.track_deployment_metrics import TOKENS_COUNTED_ON_FAILURE
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import StandardLoggingPayload
from litellm.utils import get_utc_datetime

### UNIT TESTS FOR TPM/RPM ROUTING ###

"""
- Given 2 deployments, make sure it's shuffling deployments correctly.
"""


@pytest.fixture
def restore_verbose_logger_level() -> Iterator[None]:
    original_level: Final = verbose_logger.level
    yield
    verbose_logger.setLevel(original_level)


@pytest.mark.usefixtures("restore_verbose_logger_level")
def test_tpm_rpm_updated():
    from tests.unit.create_mock_standard_logging_payload import create_standard_logging_payload

    test_cache = DualCache()
    lowest_tpm_logger = LowestTPMLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    deployment_id = "1234"
    deployment = "azure/gpt-4.1-mini"
    total_tokens = 50
    standard_logging_payload: StandardLoggingPayload = create_standard_logging_payload()
    standard_logging_payload["model_group"] = model_group
    standard_logging_payload["model_id"] = deployment_id
    standard_logging_payload["total_tokens"] = total_tokens
    standard_logging_payload["hidden_params"]["litellm_model_name"] = deployment
    kwargs = {
        "litellm_params": {
            "model": deployment,
            "metadata": {
                "model_group": model_group,
                "deployment": deployment,
            },
            "model_info": {"id": deployment_id},
        },
        "standard_logging_object": standard_logging_payload,
    }

    litellm_deployment_dict: DeploymentTypedDict = {
        "model_name": model_group,
        "litellm_params": {"model": deployment},
        "model_info": {"id": deployment_id},
    }

    start_time = time.time()
    response_obj = {"usage": {"total_tokens": total_tokens}}
    end_time = time.time()
    lowest_tpm_logger.pre_call_check(deployment=litellm_deployment_dict)
    lowest_tpm_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    dt = get_utc_datetime()
    current_minute = dt.strftime("%H-%M")
    tpm_count_api_key = f"{deployment_id}:{deployment}:tpm:{current_minute}"
    rpm_count_api_key = f"{deployment_id}:{deployment}:rpm:{current_minute}"

    assert response_obj["usage"]["total_tokens"] == test_cache.get_cache(key=tpm_count_api_key)
    assert 1 == test_cache.get_cache(key=rpm_count_api_key)


# test_tpm_rpm_updated()


@pytest.mark.usefixtures("restore_verbose_logger_level")
def test_get_available_deployments():
    from tests.unit.create_mock_standard_logging_payload import create_standard_logging_payload

    test_cache = DualCache()
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "azure/gpt-4.1-mini"},
            "model_info": {"id": "1234"},
        },
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "azure/gpt-4.1-mini"},
            "model_info": {"id": "5678"},
        },
    ]
    lowest_tpm_logger = LowestTPMLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    ## DEPLOYMENT 1 ##
    total_tokens = 50
    deployment_id = "1234"
    deployment = "azure/gpt-4.1-mini"
    standard_logging_payload = create_standard_logging_payload()
    standard_logging_payload["model_group"] = model_group
    standard_logging_payload["model_id"] = deployment_id
    standard_logging_payload["total_tokens"] = total_tokens
    standard_logging_payload["hidden_params"]["litellm_model_name"] = deployment
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": deployment,
            },
            "model_info": {"id": deployment_id},
        },
        "standard_logging_object": standard_logging_payload,
    }
    start_time = time.time()
    response_obj = {"usage": {"total_tokens": total_tokens}}
    end_time = time.time()
    lowest_tpm_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    ## DEPLOYMENT 2 ##
    total_tokens = 20
    deployment_id = "5678"
    standard_logging_payload: StandardLoggingPayload = create_standard_logging_payload()
    standard_logging_payload["model_group"] = model_group
    standard_logging_payload["model_id"] = deployment_id
    standard_logging_payload["total_tokens"] = total_tokens
    standard_logging_payload["hidden_params"]["litellm_model_name"] = deployment
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": model_group,
                "deployment": deployment,
            },
            "model_info": {"id": deployment_id},
        },
        "standard_logging_object": standard_logging_payload,
    }
    start_time = time.time()
    response_obj = {"usage": {"total_tokens": total_tokens}}
    end_time = time.time()
    lowest_tpm_logger.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )

    ## CHECK WHAT'S SELECTED ##
    assert (
        lowest_tpm_logger.get_available_deployments(
            model_group=model_group,
            healthy_deployments=model_list,
            input=["Hello world"],
        )["model_info"]["id"]
        == "5678"
    )


# test_get_available_deployments()


@pytest.mark.usefixtures("restore_verbose_logger_level")
def test_router_get_available_deployments():
    """
    Test if routers 'get_available_deployments' returns the lowest tpm deployment
    """
    from tests.unit.create_mock_standard_logging_payload import create_standard_logging_payload

    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "rpm": 1440,
            },
            "model_info": {"id": 1},
        },
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-35-turbo",
                "api_key": "os.environ/AZURE_EUROPE_API_KEY",
                "api_base": "https://my-endpoint-europe-berri-992.openai.azure.com",
                "rpm": 6,
            },
            "model_info": {"id": 2},
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="usage-based-routing-v2",
        set_verbose=False,
        num_retries=3,
    )  # type: ignore

    print(f"router id's: {router.get_model_ids()}")
    ## DEPLOYMENT 1 ##
    deployment_id = 1
    standard_logging_payload: StandardLoggingPayload = create_standard_logging_payload()
    standard_logging_payload["model_group"] = "azure-model"
    standard_logging_payload["model_id"] = str(deployment_id)
    total_tokens = 50
    standard_logging_payload["total_tokens"] = total_tokens
    standard_logging_payload["hidden_params"]["litellm_model_name"] = "azure/gpt-turbo"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 1},
        },
        "standard_logging_object": standard_logging_payload,
    }
    start_time = time.time()
    response_obj = {"usage": {"total_tokens": total_tokens}}
    end_time = time.time()
    router.lowesttpm_logger_v2.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )
    ## DEPLOYMENT 2 ##
    deployment_id = 2
    standard_logging_payload = create_standard_logging_payload()
    standard_logging_payload["model_group"] = "azure-model"
    standard_logging_payload["model_id"] = str(deployment_id)
    standard_logging_payload["hidden_params"]["litellm_model_name"] = "azure/gpt-35-turbo"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": 2},
        },
        "standard_logging_object": standard_logging_payload,
    }
    start_time = time.time()
    response_obj = {"usage": {"total_tokens": 20}}
    end_time = time.time()
    router.lowesttpm_logger_v2.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )

    ## CHECK WHAT'S SELECTED ##
    # print(router.lowesttpm_logger_v2.get_available_deployments(model_group="azure-model"))
    assert router.get_available_deployment(model="azure-model")["model_info"]["id"] == "2"


# test_get_available_deployments()
# test_router_get_available_deployments()


@pytest.mark.usefixtures("restore_verbose_logger_level")
def test_router_skip_rate_limited_deployments():
    """
    Test if routers 'get_available_deployments' raises No Models Available error if max tpm would be reached by message
    """
    from tests.unit.create_mock_standard_logging_payload import create_standard_logging_payload

    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "tpm": 1440,
            },
            "model_info": {"id": 1},
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="usage-based-routing-v2",
        set_verbose=False,
        num_retries=3,
    )  # type: ignore

    ## DEPLOYMENT 1 ##
    deployment_id = 1
    total_tokens = 1439
    standard_logging_payload: StandardLoggingPayload = create_standard_logging_payload()
    standard_logging_payload["model_group"] = "azure-model"
    standard_logging_payload["model_id"] = str(deployment_id)
    standard_logging_payload["total_tokens"] = total_tokens
    standard_logging_payload["hidden_params"]["litellm_model_name"] = "azure/gpt-turbo"
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "azure-model",
            },
            "model_info": {"id": deployment_id},
        },
        "standard_logging_object": standard_logging_payload,
    }
    start_time = time.time()
    response_obj = {"usage": {"total_tokens": total_tokens}}
    end_time = time.time()
    router.lowesttpm_logger_v2.log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )

    ## CHECK WHAT'S SELECTED ##
    # print(router.lowesttpm_logger_v2.get_available_deployments(model_group="azure-model"))
    try:
        router.get_available_deployment(
            model="azure-model",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
        )
        pytest.fail(f"Should have raised No Models Available error")
    except Exception as e:
        print(f"An exception occurred! {str(e)}")


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_multiple_potential_deployments(sync_mode):
    """
    If multiple deployments have the same tpm value

    call 5 times, test if deployments are shuffled.

    -> prevents single deployment from being overloaded in high-concurrency scenario
    """

    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "tpm": 1440,
            },
        },
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo-2",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "tpm": 1440,
            },
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="usage-based-routing-v2",
        set_verbose=False,
        num_retries=3,
    )  # type: ignore

    model_ids = set()
    for _ in range(1000):
        if sync_mode:
            deployment = router.get_available_deployment(
                model="azure-model",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
            )
        else:
            deployment = await router.async_get_available_deployment(
                model="azure-model",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                request_kwargs={},
            )

        ## get id ##
        id = deployment.get("model_info", {}).get("id")
        model_ids.add(id)

    assert len(model_ids) == 2


def test_single_deployment_tpm_zero():
    import os

    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "gpt-3.5-turbo",
                "api_key": os.getenv("OPENAI_API_KEY"),
                "tpm": 0,
            },
        }
    ]

    router = litellm.Router(
        model_list=model_list,
        routing_strategy="usage-based-routing-v2",
        cache_responses=True,
    )

    model = "gpt-3.5-turbo"
    messages = [{"content": "Hello, how are you?", "role": "user"}]
    try:
        router.get_available_deployment(
            model=model,
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
        )
        pytest.fail(f"Should have raised No Models Available error")
    except Exception as e:
        print(f"it worked - {str(e)}! \n{traceback.format_exc()}")


@pytest.mark.asyncio
async def test_router_completion_streaming():
    messages = [{"role": "user", "content": "Hello, can you generate a 500 words poem?"}]
    model = "azure-model"
    model_list = [
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-turbo",
                "api_key": "os.environ/AZURE_FRANCE_API_KEY",
                "api_base": "https://openai-france-1234.openai.azure.com",
                "tpm": 1440,
                "mock_response": "Hello world",
            },
            "model_info": {"id": 1},
        },
        {
            "model_name": "azure-model",
            "litellm_params": {
                "model": "azure/gpt-35-turbo",
                "api_key": "os.environ/AZURE_EUROPE_API_KEY",
                "api_base": "https://my-endpoint-europe-berri-992.openai.azure.com",
                "tpm": 6,
                "mock_response": "Hello world",
            },
            "model_info": {"id": 2},
        },
    ]
    router = Router(
        model_list=model_list,
        routing_strategy="usage-based-routing-v2",
        set_verbose=False,
    )  # type: ignore

    ### Make 3 calls, test if 3rd call goes to lowest tpm deployment

    ## CALL 1+2
    tasks = []
    response = None
    final_response = None
    for _ in range(2):
        tasks.append(router.acompletion(model=model, messages=messages))
    response = await asyncio.gather(*tasks)

    if response is not None:
        ## CALL 3
        await asyncio.sleep(1)  # let the token update happen
        dt = get_utc_datetime()
        current_minute = dt.strftime("%H-%M")
        picked_deployment = router.lowesttpm_logger_v2.get_available_deployments(
            model_group=model,
            healthy_deployments=router.healthy_deployments,
            messages=messages,
        )
        final_response = await router.acompletion(model=model, messages=messages)
        print(f"min deployment id: {picked_deployment}")
        tpm_key = f"{model}:tpm:{current_minute}"
        rpm_key = f"{model}:rpm:{current_minute}"

        tpm_dict = router.cache.get_cache(key=tpm_key)
        print(f"tpm_dict: {tpm_dict}")
        rpm_dict = router.cache.get_cache(key=rpm_key)
        print(f"rpm_dict: {rpm_dict}")
        print(f"model id: {final_response._hidden_params['model_id']}")
        assert final_response._hidden_params["model_id"] == picked_deployment["model_info"]["id"]


# asyncio.run(test_router_completion_streaming())

"""
- Unit test for sync 'pre_call_checks' 
- Unit test for async 'async_pre_call_checks' 
"""


def test_return_potential_deployments():
    """
    Assert deployment at limit is filtered out
    """

    test_cache = DualCache()
    lowest_tpm_logger = LowestTPMLoggingHandler(router_cache=test_cache)

    args: Dict = {
        "healthy_deployments": [
            {
                "model_name": "model-test",
                "litellm_params": {
                    "rpm": 1,
                    "api_key": "sk-9876",
                    "model": "openai/gpt-3.5-turbo",
                    "mock_response": "Hello, world!",
                },
                "model_info": {
                    "id": "dd8e67fce56963bae6a60206b48d3f03faeb43be20cf0fd96a5f39b1a2bbd11d",
                    "db_model": False,
                },
            },
            {
                "model_name": "model-test",
                "litellm_params": {
                    "rpm": 10,
                    "api_key": "sk-9876",
                    "model": "openai/o1-mini",
                    "mock_response": "Hello, world, it's o1!",
                },
                "model_info": {
                    "id": "e13a56981607e1749b1433e6968ffc7df5552540ad3faa44b0b44ba4f3443bfe",
                    "db_model": False,
                },
            },
        ],
        "all_deployments": {
            "dd8e67fce56963bae6a60206b48d3f03faeb43be20cf0fd96a5f39b1a2bbd11d": None,
            "e13a56981607e1749b1433e6968ffc7df5552540ad3faa44b0b44ba4f3443bfe": None,
            "dd8e67fce56963bae6a60206b48d3f03faeb43be20cf0fd96a5f39b1a2bbd11d:tpm:02-17": 0,
            "e13a56981607e1749b1433e6968ffc7df5552540ad3faa44b0b44ba4f3443bfe:tpm:02-17": 0,
        },
        "input_tokens": 98,
        "rpm_dict": {
            "dd8e67fce56963bae6a60206b48d3f03faeb43be20cf0fd96a5f39b1a2bbd11d": 1,
            "e13a56981607e1749b1433e6968ffc7df5552540ad3faa44b0b44ba4f3443bfe": None,
        },
    }

    potential_deployments = lowest_tpm_logger._return_potential_deployments(
        healthy_deployments=args["healthy_deployments"],
        all_deployments=args["all_deployments"],
        input_tokens=args["input_tokens"],
        rpm_dict=args["rpm_dict"],
    )

    assert len(potential_deployments) == 1


@pytest.mark.asyncio
async def test_tpm_rpm_routing_model_name_checks():
    deployment = {
        "model_name": "gpt-3.5-turbo",
        "litellm_params": {
            "model": "azure/gpt-4.1-mini",
            "api_key": os.getenv("AZURE_AI_API_KEY"),
            "api_base": os.getenv("AZURE_AI_API_BASE"),
            "mock_response": "Hey, how's it going?",
        },
    }
    router = Router(model_list=[deployment], routing_strategy="usage-based-routing-v2")

    async def side_effect_pre_call_check(*args, **kwargs):
        return args[0]

    with (
        patch.object(
            router.lowesttpm_logger_v2,
            "async_pre_call_check",
            side_effect=side_effect_pre_call_check,
        ) as mock_object,
        patch.object(router.lowesttpm_logger_v2, "async_log_success_event") as mock_logging_event,
    ):
        response = await router.acompletion(model="gpt-3.5-turbo", messages=[{"role": "user", "content": "Hey!"}])

        mock_object.assert_called()
        print(f"mock_object.call_args: {mock_object.call_args[0][0]}")
        assert mock_object.call_args[0][0]["litellm_params"]["model"] == deployment["litellm_params"]["model"]

        await asyncio.sleep(1)

        mock_logging_event.assert_called()

        print(f"mock_logging_event: {mock_logging_event.call_args.kwargs}")
        standard_logging_payload: StandardLoggingPayload = mock_logging_event.call_args.kwargs.get("kwargs", {}).get(
            "standard_logging_object"
        )

        assert standard_logging_payload["hidden_params"]["litellm_model_name"] == "azure/gpt-4.1-mini"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pricing,answer",
    [
        pytest.param({}, {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}, id="refusal"),
        pytest.param({}, {"finishReason": "STOP", "content": {"parts": [{"text": "a red dot"}]}}, id="no_image"),
        pytest.param(
            {"input_cost_per_token": 0, "output_cost_per_token": 0},
            {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}},
            id="zero_priced_refusal",
        ),
    ],
)
async def test_an_image_answer_without_an_image_counts_its_answered_tokens_toward_the_deployment_tpm(
    pricing: dict[str, int], answer: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "image",
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": "https://image.invalid/v1",
                    "tpm": 1000,
                    **pricing,
                },
                "model_info": {"id": "image"},
            }
        ],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )
    billed: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(url__startswith="https://").mock(
            return_value=httpx.Response(200, json={"candidates": [answer], "usageMetadata": billed})
        )
        with pytest.raises((litellm.ContentPolicyViolationError, litellm.UnprocessableEntityError)):
            await router.aimage_generation(model="image", prompt="a single small red dot")
        with pytest.raises(litellm.RateLimitError):
            await router.aimage_generation(model="image", prompt="a single small red dot")

    assert route.call_count == 1


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function", autouse=True)
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    _invalidate_model_cost_lowercase_map()


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception as e:
            print(f"Error reloading litellm.proxy.proxy_server: {e}")
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


_IMAGE_REFUSAL: Final = {"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}
_BILLED_REFUSAL_USAGE: Final = {"promptTokenCount": 777, "candidatesTokenCount": 333, "totalTokenCount": 1110}


def _gemini_image_deployment(name: str, tpm: int | None) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "gemini/gemini-3.1-flash-image",
            "api_key": "test-key",
            "api_base": f"https://{name}.invalid/v1",
            **({} if tpm is None else {"tpm": tpm}),
        },
        "model_info": {"id": name},
    }


def test_a_sync_image_refusal_counts_its_answered_tokens_toward_the_deployment_tpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("image", 1000)],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(url__startswith="https://image.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE})
        )
        with pytest.raises(litellm.ContentPolicyViolationError):
            router.image_generation(model="image", prompt="a single small red dot")
        with pytest.raises(ValueError, match="No deployments available"):
            router.image_generation(model="image", prompt="a single small red dot")

    assert route.call_count == 1


@pytest.mark.asyncio
async def test_an_image_refusal_from_a_fallback_counts_its_answered_tokens_toward_the_fallback_tpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("outage", None), _gemini_image_deployment("image", 1000)],
        fallbacks=[{"outage": ["image"]}],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )

    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="outage",
        prompt="a single small red dot",
        litellm_call_id="image-refusal-from-a-fallback",
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://outage.invalid").mock(
            return_value=httpx.Response(500, json={"error": {"code": 500, "message": "scripted outage"}})
        )
        refusing: Final = upstream.post(url__startswith="https://image.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE})
        )
        with pytest.raises(litellm.ContentPolicyViolationError):
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
        with pytest.raises(litellm.RateLimitError):
            await router.aimage_generation(model="image", prompt="a single small red dot")

    assert refusing.call_count == 1


@pytest.mark.asyncio
async def test_an_async_image_edit_refusal_counts_its_answered_tokens_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("image", 2000)],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )
    image: Final = tmp_path / "dot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(url__startswith="https://image.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE})
        )
        for _ in range(2):
            with image.open("rb") as file, pytest.raises(litellm.ContentPolicyViolationError):
                await router.aimage_edit(model="image", image=file, prompt="make it blue")
        with image.open("rb") as file, pytest.raises(litellm.RateLimitError):
            await router.aimage_edit(model="image", image=file, prompt="make it blue")

    assert route.call_count == 2


_SERVED_IMAGE: Final = {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}]}}
_SERVED_USAGE: Final = {"promptTokenCount": 200, "candidatesTokenCount": 100, "totalTokenCount": 300}


async def _served_image_from(router: Router, **request: object) -> None:
    await router.aimage_generation(**request)
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


@pytest.mark.asyncio
async def test_a_fallback_serving_a_refused_image_counts_only_its_own_tokens_toward_its_tpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("refuser", None), _gemini_image_deployment("backup", 599)],
        fallbacks=[{"refuser": ["backup"]}],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )
    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="refuser",
        prompt="a single small red dot",
        litellm_call_id="image-refused-then-served-by-a-fallback",
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://refuser.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE})
        )
        serving: Final = upstream.post(url__startswith="https://backup.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [_SERVED_IMAGE], "usageMetadata": _SERVED_USAGE})
        )
        await _served_image_from(router, **request, litellm_logging_obj=logging_obj)
        await _served_image_from(router, model="backup", prompt="a single small red dot")
        with pytest.raises(litellm.RateLimitError):
            await router.aimage_generation(model="backup", prompt="a single small red dot")

    assert serving.call_count == 2


class _SyncSuccesses(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self._logged: Final = threading.Condition()
        self.count = 0

    def log_success_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        with self._logged:
            self.count += 1
            self._logged.notify_all()

    def wait_for(self, count: int) -> None:
        with self._logged:
            assert self._logged.wait_for(lambda: self.count >= count, timeout=10)


def test_a_sync_fallback_serving_a_refused_image_counts_only_its_own_tokens_toward_its_tpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[_gemini_image_deployment("refuser", None), _gemini_image_deployment("backup", 599)],
        fallbacks=[{"refuser": ["backup"]}],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )
    successes: Final = _SyncSuccesses()
    litellm.logging_callback_manager.add_litellm_callback(successes)
    logging_obj, request = litellm.utils.function_setup(
        original_function="image_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="refuser",
        prompt="a single small red dot",
        litellm_call_id="sync-image-refused-then-served-by-a-fallback",
    )

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://refuser.invalid").mock(
            return_value=httpx.Response(
                200, json={"candidates": [_IMAGE_REFUSAL], "usageMetadata": _BILLED_REFUSAL_USAGE}
            )
        )
        serving: Final = upstream.post(url__startswith="https://backup.invalid").mock(
            return_value=httpx.Response(200, json={"candidates": [_SERVED_IMAGE], "usageMetadata": _SERVED_USAGE})
        )
        router.image_generation(**request, litellm_logging_obj=logging_obj)
        successes.wait_for(1)
        router.image_generation(model="backup", prompt="a single small red dot")
        successes.wait_for(2)
        with pytest.raises(ValueError, match="No deployments available"):
            router.image_generation(model="backup", prompt="a single small red dot")

    assert serving.call_count == 2


_GUARDRAIL_BLOCK: Final = litellm.BadRequestError(
    message="Content blocked: keyword 'banana' detected", model="gpt-4.1-mini", llm_provider="azure"
)
_POOL: Final = "pool"
_POOL_MODEL: Final = "azure/gpt-4.1-mini"
_CAPPED: Final = "capped"
_ROOMY: Final = "roomy"
_POOL_DEPLOYMENTS: Final = [
    {"model_name": _POOL, "litellm_params": {"model": _POOL_MODEL, "tpm": 300}, "model_info": {"id": _CAPPED}},
    {"model_name": _POOL, "litellm_params": {"model": _POOL_MODEL, "tpm": 100000}, "model_info": {"id": _ROOMY}},
]


def _logged_call(
    deployment_id: str, total_tokens: int, status: str = "success", extra: Dict[str, object] | None = None
) -> Dict[str, object]:
    from tests.unit.create_mock_standard_logging_payload import create_standard_logging_payload
    payload: Final = create_standard_logging_payload()
    return {
        "litellm_params": {"metadata": {"model_group": _POOL, "deployment": _POOL_MODEL}},
        "standard_logging_object": {
            **payload,
            "status": status,
            "model_group": _POOL,
            "model_id": deployment_id,
            "total_tokens": total_tokens,
            "hidden_params": {**payload["hidden_params"], "litellm_model_name": _POOL_MODEL},
        },
        **(extra or {}),
    }


def _blocked_call(deployment_id: str, total_tokens: int) -> Dict[str, object]:
    return _logged_call(deployment_id, total_tokens, status="failure", extra={"exception": _GUARDRAIL_BLOCK})


async def _log_failure(handler: LowestTPMLoggingHandler, kwargs: Dict[str, object], use_async: bool) -> None:
    if use_async:
        await handler.async_log_failure_event(kwargs, None, None, None)
        return
    handler.log_failure_event(kwargs, None, None, None)


async def _log_success(handler: LowestTPMLoggingHandler, kwargs: Dict[str, object], use_async: bool) -> None:
    if use_async:
        await handler.async_log_success_event(kwargs, None, None, None)
        return
    handler.log_success_event(kwargs, None, None, None)


def _tokens_counted(handler: LowestTPMLoggingHandler, deployment_id: str) -> object:
    minute: Final = get_utc_datetime().strftime("%H-%M")
    return handler.router_cache.get_cache(key=f"{deployment_id}:{_POOL_MODEL}:tpm:{minute}")


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("billed_tokens", "picked"), [pytest.param(299, _ROOMY, id="billed"), pytest.param(0, _CAPPED, id="unbilled")]
)
async def test_a_blocked_call_counts_its_billed_tokens_toward_the_deployment_tpm(
    use_async: bool, billed_tokens: int, picked: str
) -> None:
    handler: Final = LowestTPMLoggingHandler(router_cache=DualCache())
    await _log_success(handler, _logged_call(_ROOMY, 1000), use_async)

    await _log_failure(handler, _blocked_call(_CAPPED, billed_tokens), use_async)

    chosen: Final = handler.get_available_deployments(
        model_group=_POOL, healthy_deployments=_POOL_DEPLOYMENTS, messages=[{"role": "user", "content": "hi"}]
    )
    assert chosen["model_info"]["id"] == picked


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_a_fallback_after_a_blocked_call_counts_only_its_own_tokens_toward_its_tpm(use_async: bool) -> None:
    handler: Final = LowestTPMLoggingHandler(router_cache=DualCache())
    await _log_failure(handler, _blocked_call(_CAPPED, 250), use_async)

    await _log_success(handler, _logged_call(_ROOMY, 265, extra={TOKENS_COUNTED_ON_FAILURE: 250}), use_async)

    assert (_tokens_counted(handler, _CAPPED), _tokens_counted(handler, _ROOMY)) == (250, 15)
