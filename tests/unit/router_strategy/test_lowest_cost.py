import asyncio, copy, importlib, os, time
from datetime import datetime
from typing import Final

import pytest

import litellm
from litellm.caching.caching import DualCache
from litellm.router_strategy.lowest_cost import LowestCostLoggingHandler
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.model_cost_table import publish
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

DEPLOYMENT_ID = "9876"
COST_KEY = "cost_map:gpt-5.5-pool"
LATENCY_KEYS = ("gpt-5.5-pool_map", "gpt-5.5-pool_cost_map")
KWARGS = {
    "litellm_params": {
        "metadata": {"model_group": "gpt-5.5-pool"},
        "model_info": {"id": DEPLOYMENT_ID},
    }
}


def _chat_response_with_no_completion_tokens() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-5.5",
        choices=[{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
        usage=litellm.Usage(prompt_tokens=12, completion_tokens=0, total_tokens=12),
    )


def _recorded_minute_counters(cache: DualCache) -> dict[str, int]:
    cached = cache.get_cache(key=COST_KEY) or {}
    minute_buckets = cached.get(DEPLOYMENT_ID, {})
    assert len(minute_buckets) == 1, f"expected one minute bucket, got {minute_buckets}"
    return next(iter(minute_buckets.values()))


def test_log_success_event_counts_a_response_with_no_completion_tokens():
    cache = DualCache()
    handler = LowestCostLoggingHandler(router_cache=cache)

    handler.log_success_event(
        kwargs=KWARGS,
        response_obj=_chat_response_with_no_completion_tokens(),
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        end_time=datetime(2026, 1, 1, 12, 0, 2),
    )

    assert _recorded_minute_counters(cache) == {"tpm": 12, "rpm": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_log_success_event_keeps_cost_bookkeeping_out_of_the_latency_routing_entry(use_async: bool):
    cache = DualCache()
    latency_entry = {DEPLOYMENT_ID: {"latency": [0.5], "time_to_first_token": [0.1]}}
    for latency_key in LATENCY_KEYS:
        cache.set_cache(key=latency_key, value=copy.deepcopy(latency_entry))
    handler = LowestCostLoggingHandler(router_cache=cache)
    call_args = {
        "kwargs": KWARGS,
        "response_obj": _chat_response_with_no_completion_tokens(),
        "start_time": datetime(2026, 1, 1, 12, 0, 0),
        "end_time": datetime(2026, 1, 1, 12, 0, 2),
    }

    if use_async:
        await handler.async_log_success_event(**call_args)
    else:
        handler.log_success_event(**call_args)

    assert [cache.get_cache(key=latency_key) for latency_key in LATENCY_KEYS] == [latency_entry, latency_entry]
    assert _recorded_minute_counters(cache) == {"tpm": 12, "rpm": 1}


_LOGGED_USAGE_OF_A_FAILED_ATTEMPT_READING_45_FROM_CACHE = {
    "metadata": {"usage_object": {"prompt_tokens_details": {"cached_tokens": 45}}}
}


def _chat_response_reading_30_of_50_tokens_from_cache() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-5.5",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        usage=litellm.Usage(
            prompt_tokens=45,
            completion_tokens=5,
            total_tokens=50,
            prompt_tokens_details={"cached_tokens": 30},
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("deployment_setting", "parallel_call_metadata", "minute_tokens"),
    [
        pytest.param({}, {}, 50, id="unset-counts-cache-reads"),
        pytest.param({"tpm_counts_cached_tokens": True}, {}, 50, id="true-counts-cache-reads"),
        pytest.param({"tpm_counts_cached_tokens": False}, {}, 20, id="false-leaves-cache-reads-out"),
        pytest.param(
            {},
            {"tpm_counts_cached_tokens": False, "model_info": {"id": "parallel", "tpm_counts_cached_tokens": False}},
            50,
            id="unset-counts-cache-reads-when-shared-metadata-names-a-parallel-deployment-that-excludes-them",
        ),
    ],
)
async def test_tpm_counts_cached_tokens_decides_whether_cache_reads_count_in_cost_routing_tpm(
    deployment_setting: dict[str, bool],
    parallel_call_metadata: dict[str, object],
    minute_tokens: int,
    use_async: bool,
):
    cache = DualCache()
    handler = LowestCostLoggingHandler(router_cache=cache)
    call_args = {
        "kwargs": {
            "standard_logging_object": _LOGGED_USAGE_OF_A_FAILED_ATTEMPT_READING_45_FROM_CACHE,
            "litellm_params": {
                **KWARGS["litellm_params"],
                "metadata": {**KWARGS["litellm_params"]["metadata"], **parallel_call_metadata},
                "model_info": {**KWARGS["litellm_params"]["model_info"], **deployment_setting},
            },
        },
        "response_obj": _chat_response_reading_30_of_50_tokens_from_cache(),
        "start_time": datetime(2026, 1, 1, 12, 0, 0),
        "end_time": datetime(2026, 1, 1, 12, 0, 2),
    }

    if use_async:
        await handler.async_log_success_event(**call_args)
    else:
        handler.log_success_event(**call_args)

    assert _recorded_minute_counters(cache) == {"tpm": minute_tokens, "rpm": 1}


@pytest.mark.asyncio
async def test_async_get_available_deployments_applies_rpm_limit_from_the_cost_entry():
    cache = DualCache()
    handler = LowestCostLoggingHandler(router_cache=cache)
    precise_minute = datetime.now().strftime("%Y-%m-%d-%H-%M")
    cache.set_cache(key=COST_KEY, value={DEPLOYMENT_ID: {precise_minute: {"tpm": 12, "rpm": 1}}})
    healthy_deployments = [{"model_info": {"id": DEPLOYMENT_ID}, "litellm_params": {"model": "gpt-5.5", "rpm": 1}}]

    picked = await handler.async_get_available_deployments(
        model_group="gpt-5.5-pool",
        healthy_deployments=healthy_deployments,
        messages=[{"role": "user", "content": "hi"}],
    )

    assert picked is None


@pytest.mark.asyncio
async def test_async_log_success_event_counts_a_response_with_no_completion_tokens():
    cache = DualCache()
    handler = LowestCostLoggingHandler(router_cache=cache)

    await handler.async_log_success_event(
        kwargs=KWARGS,
        response_obj=_chat_response_with_no_completion_tokens(),
        start_time=datetime(2026, 1, 1, 12, 0, 0),
        end_time=datetime(2026, 1, 1, 12, 0, 2),
    )

    assert _recorded_minute_counters(cache) == {"tpm": 12, "rpm": 1}


def _chat_response_with_fifteen_tokens() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-5.5",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_log_success_event_counts_no_tpm_or_rpm_for_a_response_cache_hit(use_async: bool) -> None:
    cache: Final = DualCache()
    handler: Final = LowestCostLoggingHandler(router_cache=cache)
    start: Final = datetime(2026, 1, 1, 12, 0, 0)
    end: Final = datetime(2026, 1, 1, 12, 0, 2)

    for kwargs in (KWARGS, {**KWARGS, "cache_hit": True}, {**KWARGS, "cache_hit": True}):
        if use_async:
            await handler.async_log_success_event(kwargs, _chat_response_with_fifteen_tokens(), start, end)
        else:
            handler.log_success_event(kwargs, _chat_response_with_fifteen_tokens(), start, end)

    assert _recorded_minute_counters(cache) == {"tpm": 15, "rpm": 1}


def test_request_supplied_cache_hit_still_counts_the_provider_call() -> None:
    cache: Final = DualCache()
    handler: Final = LowestCostLoggingHandler(router_cache=cache)
    start: Final = datetime(2026, 1, 1, 12, 0, 0)
    end: Final = datetime(2026, 1, 1, 12, 0, 2)
    logging_obj: Final = LitellmLogging(
        model="gpt-5.5",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=start,
        litellm_call_id="request-supplied-cache-hit",
        function_id="request-supplied-cache-hit",
    )
    logging_obj.update_environment_variables(
        model="gpt-5.5",
        optional_params={"cache_hit": True},
        custom_llm_provider="openai",
        litellm_params=KWARGS["litellm_params"],
    )
    response: Final = _chat_response_with_fifteen_tokens()
    logging_obj.prepare_response_cost(response, end)

    logging_obj._success_handler_helper_fn(result=response, start_time=start, end_time=end)
    handler.log_success_event(logging_obj.model_call_details, response, start, end)

    assert _recorded_minute_counters(cache) == {"tpm": 15, "rpm": 1}


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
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
    publish(litellm.model_cost)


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


@pytest.fixture(scope="module")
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
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_get_available_deployments():
    test_cache = DualCache()
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "openai-gpt-4"},
        },
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "groq/openai/gpt-oss-20b"},
            "model_info": {"id": "groq-llama"},
        },
    ]
    lowest_cost_logger = LowestCostLoggingHandler(
        router_cache=test_cache,
    )
    model_group = "gpt-3.5-turbo"

    ## CHECK WHAT'S SELECTED ##
    selected_model = await lowest_cost_logger.async_get_available_deployments(
        model_group=model_group, healthy_deployments=model_list
    )
    print("selected model: ", selected_model)

    assert selected_model["model_info"]["id"] == "groq-llama"


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_get_available_deployments_custom_price():
    import logging

    from litellm._logging import verbose_router_logger

    verbose_router_logger.setLevel(logging.DEBUG)
    test_cache = DualCache()
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/gpt-4.1-mini",
                "input_cost_per_token": 0.00003,
                "output_cost_per_token": 0.00003,
            },
            "model_info": {"id": "chatgpt-v-experimental"},
        },
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/chatgpt-v-1",
                "input_cost_per_token": 0.000000001,
                "output_cost_per_token": 0.00000001,
            },
            "model_info": {"id": "chatgpt-v-1"},
        },
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {
                "model": "azure/chatgpt-v-5",
                "input_cost_per_token": 10,
                "output_cost_per_token": 12,
            },
            "model_info": {"id": "chatgpt-v-5"},
        },
    ]
    lowest_cost_logger = LowestCostLoggingHandler(
        router_cache=test_cache,
    )
    model_group = "gpt-3.5-turbo"

    ## CHECK WHAT'S SELECTED ##
    selected_model = await lowest_cost_logger.async_get_available_deployments(
        model_group=model_group, healthy_deployments=model_list
    )
    print("selected model: ", selected_model)

    assert selected_model["model_info"]["id"] == "chatgpt-v-1"


async def _deploy(lowest_cost_logger, deployment_id, tokens_used, duration):
    kwargs = {
        "litellm_params": {
            "metadata": {
                "model_group": "gpt-3.5-turbo",
                "deployment": "gpt-4",
            },
            "model_info": {"id": deployment_id},
        }
    }
    start_time = time.time()
    response_obj = {"usage": {"total_tokens": tokens_used}}
    time.sleep(duration)
    end_time = time.time()
    await lowest_cost_logger.async_log_success_event(
        response_obj=response_obj,
        kwargs=kwargs,
        start_time=start_time,
        end_time=end_time,
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("ans_rpm", [1, 5])  # 1 should produce nothing, 10 should select first
@pytest.mark.asyncio
async def test_get_available_endpoints_tpm_rpm_check_async(ans_rpm):
    """
    Pass in list of 2 valid models

    Update cache with 1 model clearly being at tpm/rpm limit

    assert that only the valid model is returned
    """
    import logging

    from litellm._logging import verbose_router_logger

    verbose_router_logger.setLevel(logging.DEBUG)
    test_cache = DualCache()
    ans = "1234"
    non_ans_rpm = 3
    assert ans_rpm != non_ans_rpm, "invalid test"
    if ans_rpm < non_ans_rpm:
        ans = None
    model_list = [
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "1234", "rpm": ans_rpm},
        },
        {
            "model_name": "gpt-3.5-turbo",
            "litellm_params": {"model": "groq/llama-3.1-8b-instant"},
            "model_info": {"id": "5678", "rpm": non_ans_rpm},
        },
    ]
    lowest_cost_logger = LowestCostLoggingHandler(router_cache=test_cache)
    model_group = "gpt-3.5-turbo"
    d1 = [(lowest_cost_logger, "1234", 50, 0.01)] * non_ans_rpm
    d2 = [(lowest_cost_logger, "5678", 50, 0.01)] * non_ans_rpm

    await asyncio.gather(*[_deploy(*t) for t in [*d1, *d2]])

    asyncio.sleep(3)

    ## CHECK WHAT'S SELECTED ##
    d_ans = await lowest_cost_logger.async_get_available_deployments(
        model_group=model_group, healthy_deployments=model_list
    )
    assert (d_ans and d_ans["model_info"]["id"]) == ans

    print("selected deployment:", d_ans)


_TWO_DOLLARS_PER_TOKEN = {"input_cost_per_token": 1.0, "output_cost_per_token": 1.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "azure_litellm_params, base_model",
    [
        ({"model": "azure/my-gpt4-deploy"}, "azure/gpt-4.1"),
        ({"model": "azure/gpt-4.1"}, "azure/not-a-real-model"),
    ],
    ids=["base_model_priced", "unmapped_base_model_falls_back_to_deployment_model"],
)
async def test_cost_based_routing_prices_an_azure_deployment_through_its_base_model(
    azure_litellm_params: dict, base_model: str
):
    handler = LowestCostLoggingHandler(router_cache=DualCache())
    healthy_deployments = [
        {
            "model_name": "gpt-4.1",
            "litellm_params": {"model": "openai/gpt-4.1", **_TWO_DOLLARS_PER_TOKEN},
            "model_info": {"id": "openai-two-dollars"},
        },
        {
            "model_name": "gpt-4.1",
            "litellm_params": azure_litellm_params,
            "model_info": {"id": "azure-cost-map-priced", "base_model": base_model},
        },
    ]

    picked = await handler.async_get_available_deployments(
        model_group="gpt-4.1", healthy_deployments=healthy_deployments
    )

    assert picked is not None and picked["model_info"]["id"] == "azure-cost-map-priced", (
        "a cost-map priced Azure deployment must beat a $2 per token deployment, "
        "it loses only when it is scored at the $10 unmapped default"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("litellm_params", "expected_id"),
    [
        pytest.param(
            {"metadata": {"model_group": "demo", "model_info": {"id": "meta-id"}}, "model_info": None},
            "meta-id",
            id="null-model-info-falls-back-to-metadata",
        ),
        pytest.param(
            {
                "metadata": {"model_group": "demo", "model_info": {"id": "meta-id"}},
                "litellm_metadata": {"model_info": {"id": "litellm-meta-id"}},
                "model_info": None,
            },
            "litellm-meta-id",
            id="null-model-info-prefers-litellm-metadata-over-metadata",
        ),
        pytest.param(
            {
                "metadata": {"model_group": "demo", "model_info": {"id": "meta-id"}},
                "litellm_metadata": {"model_info": {"id": "litellm-meta-id"}},
                "model_info": {"id": "top-id"},
            },
            "top-id",
            id="valid-top-level-id-preserved",
        ),
        pytest.param(
            {"metadata": {"model_group": "demo", "model_info": {"id": "meta-id"}}, "model_info": "not-a-mapping"},
            "meta-id",
            id="non-mapping-model-info-falls-back",
        ),
        pytest.param(
            {"metadata": {"model_group": "demo"}, "model_info": {"id": 0}},
            "0",
            id="zero-int-id-normalized-to-str",
        ),
        pytest.param(
            {"metadata": {"model_group": "demo"}, "model_info": {"id": 42}},
            "42",
            id="int-id-normalized-to-str",
        ),
    ],
)
async def test_log_success_event_resolves_deployment_id_with_null_or_nested_model_info(
    use_async: bool, litellm_params: dict[str, object], expected_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestCostLoggingHandler(router_cache=cache)
    logged_errors: Final[list[tuple[object, ...]]] = []
    monkeypatch.setattr(litellm.verbose_logger, "exception", lambda *args: logged_errors.append(args))
    now: Final = datetime(2026, 1, 1, 12, 0, 0)
    kwargs: Final[dict[str, object]] = {"litellm_params": litellm_params}

    if use_async:
        await handler.async_log_success_event(kwargs, None, now, now)
    else:
        handler.log_success_event(kwargs, None, now, now)

    cached: Final = cache.get_cache(key="cost_map:demo") or {}
    assert list(cached.keys()) == [expected_id]
    minute_buckets: Final = cached[expected_id]
    assert len(minute_buckets) == 1
    assert next(iter(minute_buckets.values())) == {"tpm": 0, "rpm": 1}
    assert logged_errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"litellm_params": {"metadata": {"model_group": "demo"}, "model_info": None}}, id="no-id"),
        pytest.param({"litellm_params": {"metadata": {}, "model_info": {"id": "dep"}}}, id="no-model-group"),
        pytest.param({"litellm_params": {"metadata": None, "model_info": {"id": "dep"}}}, id="null-metadata"),
        pytest.param({"litellm_params": {"metadata": {"model_group": "demo"}, "model_info": {"id": True}}}, id="bool-id"),
        pytest.param({"litellm_params": None}, id="null-litellm-params"),
    ],
)
async def test_log_success_event_skips_unidentifiable_deployment_without_exception(
    use_async: bool, kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    cache: Final = DualCache()
    handler: Final = LowestCostLoggingHandler(router_cache=cache)
    logged_errors: Final[list[tuple[object, ...]]] = []
    monkeypatch.setattr(litellm.verbose_logger, "exception", lambda *args: logged_errors.append(args))
    now: Final = datetime(2026, 1, 1, 12, 0, 0)

    if use_async:
        await handler.async_log_success_event(kwargs, None, now, now)
    else:
        handler.log_success_event(kwargs, None, now, now)

    assert cache.get_cache(key="cost_map:demo") is None
    assert logged_errors == []


@pytest.mark.asyncio
async def test_async_log_success_event_logs_its_own_callback_name_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingCache:
        async def async_get_cache(self, key: str) -> object:
            raise RuntimeError("cache down")

    handler: Final = LowestCostLoggingHandler(router_cache=_FailingCache())  # type: ignore[arg-type]
    logged_errors: Final[list[tuple[object, ...]]] = []
    monkeypatch.setattr(litellm.verbose_logger, "exception", lambda *args: logged_errors.append(args))
    now: Final = datetime(2026, 1, 1, 12, 0, 0)
    kwargs: Final[dict[str, object]] = {"litellm_params": {"metadata": {"model_group": "demo"}, "model_info": {"id": "dep"}}}

    await handler.async_log_success_event(kwargs, None, now, now)

    assert len(logged_errors) == 1
    assert "lowest_cost.py::async_log_success_event()" in str(logged_errors[0][0])
