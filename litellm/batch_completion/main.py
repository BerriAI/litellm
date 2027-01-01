from collections.abc import Coroutine, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from concurrent.futures import Future as _Future
from itertools import chain
from types import MappingProxyType
from typing import Final

import litellm
from litellm._logging import print_verbose, verbose_logger
from litellm.integrations.litellm_agent.litellm_agent_model_resolver import (
    LITELLM_AGENT_PREFIX as _LITELLM_AGENT_PREFIX,
)
from litellm.integrations.litellm_agent.litellm_agent_model_resolver import (
    routes_behind_the_agent_prefix as _routes_behind_the_agent_prefix,
)
from litellm.litellm_core_utils.core_helpers import (
    KeywordArguments,
    iter_items,
    length_of,
    require_attributes,
    unpackable_mapping,
    without,
)
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import ModelResponse, with_deployment_extra_body
from litellm.utils import get_optional_params

from ..llms.vllm.completion import handler as vllm_handler


def batch_completion(
    model: str,
    # Optional OpenAI params: see https://platform.openai.com/docs/api-reference/chat/create
    messages: list = [],
    functions: Sequence[object] | None = None,
    function_call: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    n: int | None = None,
    stream: bool | None = None,
    stop: object = None,
    max_tokens: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    logit_bias: Mapping[str, object] | None = None,
    user: str | None = None,
    deployment_id: object = None,
    request_timeout: int | None = None,
    timeout: int | None = 600,
    max_workers: int | None = 100,
    # Optional liteLLM function params
    **kwargs: object,
):
    """
    Batch litellm.completion function for a given model.

    Args:
        model (str): The model to use for generating completions.
        messages (List, optional): List of messages to use as input for generating completions. Defaults to [].
        functions (List, optional): List of functions to use as input for generating completions. Defaults to [].
        function_call (str, optional): The function call to use as input for generating completions. Defaults to "".
        temperature (float, optional): The temperature parameter for generating completions. Defaults to None.
        top_p (float, optional): The top-p parameter for generating completions. Defaults to None.
        n (int, optional): The number of completions to generate. Defaults to None.
        stream (bool, optional): Whether to stream completions or not. Defaults to None.
        stop (optional): The stop parameter for generating completions. Defaults to None.
        max_tokens (float, optional): The maximum number of tokens to generate. Defaults to None.
        presence_penalty (float, optional): The presence penalty for generating completions. Defaults to None.
        frequency_penalty (float, optional): The frequency penalty for generating completions. Defaults to None.
        logit_bias (dict, optional): The logit bias for generating completions. Defaults to {}.
        user (str, optional): The user string for generating completions. Defaults to "".
        deployment_id (optional): The deployment ID for generating completions. Defaults to None.
        request_timeout (int, optional): The request timeout for generating completions. Defaults to None.
        max_workers (int,optional): The maximum number of threads to use for parallel processing.

    Returns:
        list: A list of completion results.
    """
    args: Final = MappingProxyType[str, object](locals())

    batch_messages: Final = messages
    completions: Final[
        list[
            _Future[
                ModelResponse | CustomStreamWrapper | Coroutine[object, object, ModelResponse | CustomStreamWrapper]
            ]
        ]
    ] = []
    model = model
    custom_llm_provider = None
    if model.split("/", 1)[0] in litellm.provider_list:
        custom_llm_provider = model.split("/", 1)[0]
        model = model.split("/", 1)[1]
    if custom_llm_provider == "vllm":
        optional_params: Final = get_optional_params(
            functions=functions,
            function_call=function_call,
            temperature=temperature,
            top_p=top_p,
            n=n,
            stream=stream or False,
            stop=stop,
            max_tokens=max_tokens,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            logit_bias=logit_bias,
            user=user,
            # params to identify the model
            model=model,
            custom_llm_provider=custom_llm_provider,
        )
        results = vllm_handler.batch_completions(
            model=model,
            messages=batch_messages,
            custom_prompt_dict=litellm.custom_prompt_dict,
            optional_params=optional_params,
        )
    # all non VLLM models for batch completion models
    else:

        def chunks(lst: Sequence[object], n: int) -> Iterator[Sequence[object]]:
            """Yield successive n-sized chunks from lst."""
            for i in range(0, len(lst), n):
                yield lst[i : i + n]

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for sub_batch in chunks(batch_messages, 100):
                for message_list in sub_batch:
                    kwargs_modified = dict(args)
                    kwargs_modified.pop("max_workers")
                    kwargs_modified["messages"] = message_list
                    del kwargs_modified["kwargs"]
                    future = executor.submit(litellm.completion, **kwargs_modified, **kwargs)
                    completions.append(future)

        # Retrieve the results from the futures
        # results = [future.result() for future in completions]
        # return exceptions if any
        collected: Final[
            list[
                ModelResponse
                | CustomStreamWrapper
                | Coroutine[object, object, ModelResponse | CustomStreamWrapper]
                | Exception
            ]
        ] = []
        for future in completions:
            try:
                collected.append(future.result())
            except Exception as exc:
                collected.append(exc)
        results = collected

    return results


def _deployments_named(entries: Sequence[KeywordArguments], model: str) -> tuple[Mapping[str, object], ...]:
    return tuple(
        MappingProxyType(with_deployment_extra_body({**unpackable_mapping(entry["litellm_params"])}))
        for entry in entries
        if entry["model_name"] == model
    )


def _each_with_a_model(deployments: tuple[Mapping[str, object], ...], model: str) -> tuple[Mapping[str, object], ...]:
    if any("model" not in deployment for deployment in deployments):
        raise litellm.BadRequestError(
            message=f"every model_list deployment named {model} needs a model in its litellm_params",
            model=model,
            llm_provider=None,
        )
    return deployments


def _provider_for(deployment: Mapping[str, object], caller_provider: object) -> object:
    return caller_provider if caller_provider is not None else deployment.get("custom_llm_provider")


def _behind_the_agent_prefix(deployment: Mapping[str, object], caller_provider: object) -> Mapping[str, object]:
    model: Final = deployment["model"]
    if not isinstance(model, str) or not _routes_behind_the_agent_prefix(
        model, _provider_for(deployment, caller_provider), deployment.get("use_litellm_proxy")
    ):
        return deployment
    return MappingProxyType({**deployment, "model": model.removeprefix(_LITELLM_AGENT_PREFIX)})


def _served_through(
    entries: Sequence[KeywordArguments], deployment: Mapping[str, object], caller_provider: object
) -> tuple[Mapping[str, object], ...]:
    agent_model: Final = deployment["model"]
    if not isinstance(agent_model, str) or not _routes_behind_the_agent_prefix(
        agent_model, _provider_for(deployment, caller_provider), deployment.get("use_litellm_proxy")
    ):
        return (deployment,)
    served_name: Final = agent_model.removeprefix(_LITELLM_AGENT_PREFIX)
    served: Final = _deployments_named(entries, served_name)
    if not served:
        return (_behind_the_agent_prefix(deployment, caller_provider),)
    agent_params: Final = without(deployment, "model")
    return tuple(
        _behind_the_agent_prefix(MappingProxyType({**target, **agent_params}), caller_provider)
        for target in _each_with_a_model(served, served_name)
    )


def served_slots(
    model_list: Sequence[object], model: str, caller_provider: object = None
) -> tuple[tuple[Mapping[str, object], ...], ...]:
    entries: Final = tuple(unpackable_mapping(entry) for entry in model_list)
    deployments: Final = _deployments_named(entries, model)
    if not deployments:
        raise litellm.BadRequestError(
            message=f"model_list has no deployment named {model}", model=model, llm_provider=None
        )
    return tuple(
        _served_through(entries, deployment, caller_provider) for deployment in _each_with_a_model(deployments, model)
    )


def deployments_for(
    model_list: Sequence[object], model: str, caller_provider: object = None
) -> tuple[Mapping[str, object], ...]:
    return tuple(chain.from_iterable(served_slots(model_list, model, caller_provider)))


def _first_answer_from(
    slot: Sequence[KeywordArguments], request: KeywordArguments, nested_kwargs: KeywordArguments
) -> object:
    *earlier, last = slot
    for deployment in earlier:
        try:
            return litellm.completion(**{**request, **deployment, **nested_kwargs})
        except Exception as error:  # noqa: BLE001  # a failed deployment moves the call on to the next one
            verbose_logger.exception("model_list deployment %s failed: %s", deployment["model"], error)
    return litellm.completion(**{**request, **last, **nested_kwargs})


async def acompletion_from_deployments(
    deployments: Sequence[Mapping[str, object]],
    request: Mapping[str, object],
    nested_kwargs: Mapping[str, object],
) -> ModelResponse | CustomStreamWrapper:
    *earlier, last = deployments
    for deployment in earlier:
        try:
            return await litellm.acompletion(**{**request, **deployment, **nested_kwargs})
        except Exception as error:  # noqa: BLE001  # a failed deployment moves the call on to the next one
            verbose_logger.exception("model_list deployment %s failed: %s", deployment["model"], error)
    return await litellm.acompletion(**{**request, **last, **nested_kwargs})


# send one request to multiple models
# return as soon as one of the llms responds
def batch_completion_models(*args: object, **kwargs: object):
    """
    Send a request to multiple language models concurrently and return the response
    as soon as one of the models responds.

    Args:
        *args: Variable-length positional arguments passed to the completion function.
        **kwargs: Additional keyword arguments:
            - models (str or list of str): The language models to send requests to.
            - Other keyword arguments to be passed to the completion function.

    Returns:
        str or None: The response from one of the language models, or None if no response is received.

    Note:
        This function utilizes a ThreadPoolExecutor to parallelize requests to multiple models.
        It sends requests concurrently and returns the response from the first model that responds.
    """

    if "model" in kwargs:
        kwargs.pop("model")
    if "models" in kwargs:
        models: Final = kwargs["models"]
        kwargs.pop("models")
        futures = {}
        with ThreadPoolExecutor(max_workers=length_of(models)) as executor:
            for model in iter_items(models):
                futures[model] = executor.submit(litellm.completion, *args, model=model, **kwargs)

            for model, future in sorted(
                futures.items(), key=lambda x: require_attributes(models, list[object], "index").index(x[0])
            ):
                if future.result() is not None:
                    return future.result()
    elif "deployments" in kwargs or "deployment_slots" in kwargs:
        slots: Final = (
            tuple(
                tuple(unpackable_mapping(deployment) for deployment in iter_items(slot))
                for slot in iter_items(kwargs.pop("deployment_slots"))
            )
            if "deployment_slots" in kwargs
            else tuple((unpackable_mapping(deployment),) for deployment in iter_items(kwargs.pop("deployments")))
        )
        kwargs.pop("model_list")
        nested_kwargs: Final = unpackable_mapping(kwargs.pop("kwargs", {}))
        futures = {}
        with ThreadPoolExecutor(max_workers=length_of(slots)) as executor:
            for index, slot in enumerate(slots):
                futures[index] = executor.submit(_first_answer_from, slot, kwargs, nested_kwargs)

            while futures:
                # wait for the first returned future
                print_verbose("\n\n waiting for next result\n\n")
                done, _ = wait(futures.values(), return_when=FIRST_COMPLETED)
                print_verbose(f"done list\n{done}")
                for future in done:
                    try:
                        result = future.result()
                        return result
                    except Exception:
                        # if model 1 fails, continue with response from model 2, model3
                        print_verbose("\n\ngot an exception, ignoring, removing from futures")
                        print_verbose(futures)
                        new_futures = {}
                        for key, value in futures.items():
                            if future == value:
                                print_verbose(f"removing key{key}")
                                continue
                            else:
                                new_futures[key] = value
                        futures = new_futures
                        print_verbose(f"new futures{futures}")
                        continue

                print_verbose("\n\ndone looping through futures\n\n")
                print_verbose(futures)

    return None  # If no response is received from any model


def batch_completion_models_all_responses(
    *args: object, **kwargs: object
) -> Sequence[ModelResponse | CustomStreamWrapper | Coroutine[object, object, ModelResponse | CustomStreamWrapper]]:
    """
    Send a request to multiple language models concurrently and return a list of responses
    from all models that respond.

    Args:
        *args: Variable-length positional arguments passed to the completion function.
        **kwargs: Additional keyword arguments:
            - models (str or list of str): The language models to send requests to.
            - Other keyword arguments to be passed to the completion function.

    Returns:
        list: A list of responses from the language models that responded.

    Note:
        This function utilizes a ThreadPoolExecutor to parallelize requests to multiple models.
        It sends requests concurrently and collects responses from all models that respond.
    """
    import concurrent.futures

    # ANSI escape codes for colored output

    if "model" in kwargs:
        kwargs.pop("model")
    if "models" in kwargs:
        models = kwargs.pop("models")
    else:
        raise Exception("'models' param not in kwargs")

    if isinstance(models, str):
        models = [models]
    elif isinstance(models, (list, tuple)):
        models = list(models)
    else:
        raise TypeError("'models' must be a string or list of strings")

    if len(models) == 0:
        return []

    responses: Final[
        list[ModelResponse | CustomStreamWrapper | Coroutine[object, object, ModelResponse | CustomStreamWrapper]]
    ] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures: Final = [executor.submit(litellm.completion, *args, model=model, **kwargs) for model in models]

        for future in futures:
            try:
                result = future.result()
                if result is not None:
                    responses.append(result)
            except Exception as e:
                print_verbose(f"batch_completion_models_all_responses: model request failed: {e}")
                continue

    return responses
