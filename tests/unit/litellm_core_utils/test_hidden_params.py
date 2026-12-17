import pickle
from collections.abc import Callable
from typing import ClassVar, Final

import pytest
from openai import BaseModel as OpenAIBaseModel
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, ConfigDict, PrivateAttr

from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR,
    get_hidden_params,
    get_hidden_params_storage,
    get_or_create_hidden_params,
    served_from_cache,
    set_extra_attribute,
    set_hidden_param,
    set_hidden_params,
)
from litellm.llms.openai.completion.transformation import OpenAITextCompletionConfig
from litellm.types.decisions import DecisionsResponse
from litellm.types.llms.base import HiddenParams
from litellm.types.utils import ModelResponse, ModelResponseStream, TextChoices, TextCompletionResponse, Usage


def test_get_and_set_hidden_params_on_plain_object() -> None:
    class PlainResponse:
        def __init__(self) -> None:
            self._hidden_params = {"existing": True}

    response: Final = PlainResponse()
    stored: Final = get_hidden_params(response)
    assert stored is response._hidden_params

    replacement: Final = {"replacement": True}
    set_hidden_params(response, replacement)

    assert response._hidden_params is replacement
    assert get_hidden_params(response) is replacement


def test_get_and_set_hidden_params_on_dict() -> None:
    response: Final = {"_hidden_params": {"existing": True}}
    stored: Final = get_hidden_params(response)

    assert stored is response["_hidden_params"]

    replacement: Final = {"replacement": True}
    set_hidden_params(response, replacement)

    assert response["_hidden_params"] is replacement
    assert get_hidden_params(response) is replacement


def test_get_hidden_params_storage_preserves_supported_storage_identity() -> None:
    class PlainResponse:
        pass

    dict_storage: Final[dict[str, object]] = {"model_id": "dict-model"}
    model_storage: Final = HiddenParams(model_id="model-storage")
    dict_response: Final = PlainResponse()
    model_response: Final = PlainResponse()
    setattr(dict_response, HIDDEN_PARAMS_ATTR, dict_storage)
    setattr(model_response, HIDDEN_PARAMS_ATTR, model_storage)

    assert get_hidden_params_storage(dict_response) is dict_storage
    assert get_hidden_params_storage(model_response) is model_storage


_UPSTREAM_CHUNK_FIELDS: Final = {
    "id": "chunk",
    "choices": [],
    "created": 1,
    "model": "m",
    "object": "chat.completion.chunk",
}


def _chunk_with_assigned_hidden_params(hidden_params: dict[str, object]) -> ChatCompletionChunk:
    chunk: Final = ChatCompletionChunk(**_UPSTREAM_CHUNK_FIELDS)
    setattr(chunk, HIDDEN_PARAMS_ATTR, hidden_params)
    return chunk


@pytest.mark.parametrize(
    "build_chunk",
    [
        _chunk_with_assigned_hidden_params,
        lambda hidden_params: ChatCompletionChunk(**_UPSTREAM_CHUNK_FIELDS, _hidden_params=hidden_params),
        lambda hidden_params: ChatCompletionChunk.model_construct(
            **_UPSTREAM_CHUNK_FIELDS, _hidden_params=hidden_params
        ),
    ],
    ids=["assigned", "constructor_extra", "model_construct_extra"],
)
def test_get_hidden_params_storage_reads_upstream_chunk_hidden_params(build_chunk) -> None:
    hidden_params: Final[dict[str, object]] = {"is_finished": True}

    assert get_hidden_params_storage(build_chunk(hidden_params)) is hidden_params


def test_get_hidden_params_storage_is_none_for_upstream_chunk_without_hidden_params() -> None:
    assert get_hidden_params_storage(ChatCompletionChunk(**_UPSTREAM_CHUNK_FIELDS)) is None


def test_get_or_create_hidden_params_sets_empty_dict_on_plain_object() -> None:
    class PlainResponse:
        pass

    response: Final = PlainResponse()
    hidden_params: Final = get_or_create_hidden_params(response)

    assert response._hidden_params is hidden_params
    assert hidden_params == {}


def test_set_hidden_param_writes_existing_hidden_params_in_place() -> None:
    class PlainResponse:
        pass

    storage: Final = HiddenParams(response_cost=0.25)
    response: Final = PlainResponse()
    setattr(response, HIDDEN_PARAMS_ATTR, storage)

    set_hidden_param(response, "k", "value")

    assert getattr(response, HIDDEN_PARAMS_ATTR) is storage
    assert storage["k"] == "value"


def test_set_hidden_param_creates_dict_storage_when_missing_or_none() -> None:
    class PlainResponse:
        pass

    missing_response: Final = PlainResponse()
    none_response: Final = PlainResponse()
    setattr(none_response, HIDDEN_PARAMS_ATTR, None)

    set_hidden_param(missing_response, "k", "missing")
    set_hidden_param(none_response, "k", "none")

    assert getattr(missing_response, HIDDEN_PARAMS_ATTR) == {"k": "missing"}
    assert getattr(none_response, HIDDEN_PARAMS_ATTR) == {"k": "none"}


def test_set_hidden_param_writes_existing_dict_storage_in_place() -> None:
    class PlainResponse:
        pass

    storage: Final[dict[str, object]] = {"existing": True}
    response: Final = PlainResponse()
    setattr(response, HIDDEN_PARAMS_ATTR, storage)

    set_hidden_param(response, "k", "value")

    assert getattr(response, HIDDEN_PARAMS_ATTR) is storage
    assert storage == {"existing": True, "k": "value"}


def test_set_hidden_param_rejects_unsupported_storage_without_replacing_it() -> None:
    class PlainResponse:
        pass

    storage: Final = object()
    response: Final = PlainResponse()
    setattr(response, HIDDEN_PARAMS_ATTR, storage)

    with pytest.raises(TypeError, match="unsupported hidden params storage: object"):
        set_hidden_param(response, "k", "value")

    assert getattr(response, HIDDEN_PARAMS_ATTR) is storage


def test_get_or_create_hidden_params_wraps_hidden_params_storage() -> None:
    class PlainResponse:
        pass

    storage: Final = HiddenParams(
        response_cost=0.25,
        headers={"x-ratelimit-remaining-requests": "5"},
    )
    response: Final = PlainResponse()
    setattr(response, HIDDEN_PARAMS_ATTR, storage)

    hidden_params: Final = get_or_create_hidden_params(response)

    assert getattr(response, HIDDEN_PARAMS_ATTR) is storage
    assert hidden_params["response_cost"] == 0.25
    assert hidden_params["headers"] == {"x-ratelimit-remaining-requests": "5"}
    assert "headers" in hidden_params
    assert "headers" in tuple(hidden_params)

    nested: Final = hidden_params.setdefault("nested", {})
    assert hidden_params.setdefault("nested", {}) is nested
    assert storage.nested is nested

    del hidden_params["headers"]
    assert "headers" not in hidden_params
    assert "headers" not in tuple(hidden_params)


def test_hidden_params_model_view_excludes_unset_fields() -> None:
    class PlainResponse:
        pass

    storage: Final = HiddenParams()
    response: Final = PlainResponse()
    setattr(response, HIDDEN_PARAMS_ATTR, storage)
    view: Final = get_or_create_hidden_params(response)

    assert not view
    assert list(view) == []
    assert "response_cost" not in view
    assert "_response_ms" not in view
    assert view.get("model_id", "d") == "d"
    assert "_response_ms" not in storage.model_fields_set

    with pytest.raises(KeyError, match="response_cost"):
        del view["response_cost"]

    view["model_id"] = "m"
    view["extra"] = 1

    assert "model_id" in view
    assert "extra" in view
    assert set(view) == {"model_id", "extra"}
    assert "model_id" in storage.model_fields_set
    assert "extra" in (storage.model_extra or {})
    assert storage.model_id == "m"
    assert storage.model_extra == {"extra": 1}

    fallback_response: Final = PlainResponse()
    setattr(fallback_response, HIDDEN_PARAMS_ATTR, HiddenParams())
    fallback_view: Final = get_or_create_hidden_params(fallback_response)
    merged_after_fallback: Final = {**fallback_view, **{"model_id": "m1"}}
    merged_before_fallback: Final = {**{"model_id": "m1"}, **fallback_view}

    assert merged_after_fallback == {"model_id": "m1"}
    assert merged_before_fallback == {"model_id": "m1"}


def test_hidden_params_model_dump_includes_response_ms_when_excluding_unset() -> None:
    storage: Final = HiddenParams(response_cost=1.0)

    assert "_response_ms" in storage.model_dump(exclude_unset=True)


def test_openai_text_completion_conversion_preserves_hidden_params_storage() -> None:
    source: Final = TextCompletionResponse(
        id="cmpl-test",
        object="text_completion",
        created=1,
        model="gpt-3.5-turbo-instruct",
        choices=[TextChoices(text="hello", index=0, logprobs=None, finish_reason="stop")],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    response: Final = ModelResponse()
    storage: Final = HiddenParams(response_cost=0.25)
    setattr(response, HIDDEN_PARAMS_ATTR, storage)

    converted: Final = OpenAITextCompletionConfig().convert_to_chat_model_response_object(
        response_object=source,
        model_response_object=response,
    )

    assert converted is response
    assert getattr(response, HIDDEN_PARAMS_ATTR) is storage
    assert storage["original_response"] is source


def test_get_hidden_params_preserves_model_response_identity() -> None:
    response: Final = ModelResponse()

    assert get_hidden_params(response) is response.hidden_params


def test_get_hidden_params_returns_none_for_non_dict_storage() -> None:
    class PlainResponse:
        def __init__(self) -> None:
            self._hidden_params = object()

    response: Final = PlainResponse()

    assert get_hidden_params(response) is None
    assert get_hidden_params_storage(response) is None


def test_set_hidden_params_replaces_frozen_decisions_response_private_attr() -> None:
    response: Final = DecisionsResponse(model="decider", answers={}, usage=None)
    replacement: Final = {"replacement": True}

    set_hidden_params(response, replacement)

    assert response.hidden_params is replacement
    assert response._hidden_params is replacement


@pytest.mark.parametrize(
    "hidden_params, expected",
    [
        ({"cache_hit": True}, True),
        ({"cache_hit": None}, False),
        ({"cache_hit": False}, False),
        ({"cache_hit": "True"}, False),
        ({}, False),
    ],
)
def test_served_from_cache_is_true_only_for_a_response_the_cache_stamped(
    hidden_params: dict[str, object], expected: bool
) -> None:
    model_response: Final = ModelResponse()
    set_hidden_params(model_response, dict(hidden_params))

    assert served_from_cache(model_response) is expected
    assert served_from_cache({HIDDEN_PARAMS_ATTR: dict(hidden_params)}) is expected
    assert served_from_cache(object()) is False


class _ExtraModel(BaseModel):  # frozen-ok: the assignment tests need a model that accepts attribute writes
    model_config = ConfigDict(extra="allow")

    declared: str | None = None
    marker: ClassVar[str | None] = None
    unset_marker: ClassVar[int]
    _secret: str = PrivateAttr(default="hidden")

    @property
    def doubled(self) -> str | None:
        return self.declared

    @doubled.setter
    def doubled(self, value: str) -> None:
        self.declared = value * 2


class _FrozenExtraModel(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class _ValidatedExtraModel(BaseModel):  # frozen-ok: the assignment tests need a model that accepts attribute writes
    model_config = ConfigDict(extra="allow", validate_assignment=True)

    __pydantic_extra__: dict[str, int]


class _IgnoredExtraModel(BaseModel):  # frozen-ok: the assignment tests need a model that accepts attribute writes
    model_config = ConfigDict(extra="ignore")


class _MirroringModel(BaseModel):  # frozen-ok: the assignment tests need a model that accepts attribute writes
    model_config = ConfigDict(extra="allow")

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        super().__setattr__(f"{name}_copy", value)


class _NoneClassAttribute:
    inherited = None


class _InheritingExtraModel(_NoneClassAttribute, BaseModel):  # frozen-ok: assignment tests need attribute writes
    model_config = ConfigDict(extra="allow")


class _ForbiddingOpenAIModel(OpenAIBaseModel):  # frozen-ok: assignment tests need attribute writes
    model_config = ConfigDict(extra="forbid")


def _assignment_outcome(model: BaseModel, assign: Callable[[], None], name: str) -> tuple[object, ...]:
    try:
        assign()
    except (AttributeError, ValueError) as error:
        return type(error), str(error)
    return model.model_dump(), getattr(model, name), model.model_fields_set, model.model_dump_json()


@pytest.mark.parametrize(
    "build, name, value",
    [
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "fresh", 1, id="new-extra"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "existing", 2, id="existing-extra-keeps-order"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "declared", "x", id="declared-field"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "doubled", "ab", id="property"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "_free", 1, id="undeclared-underscore-name"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "_secret", "x", id="private-attribute"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "marker", 1, id="class-var"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "unset_marker", 1, id="class-var-without-value"),
        pytest.param(lambda: _ExtraModel(existing=1, later=3), "model_config", 1, id="class-attribute"),
        pytest.param(_FrozenExtraModel, "fresh", 1, id="frozen"),
        pytest.param(_ValidatedExtraModel, "fresh", "5", id="validate-assignment"),
        pytest.param(_IgnoredExtraModel, "fresh", 1, id="extra-ignore"),
        pytest.param(_MirroringModel, "fresh", 1, id="setattr-override"),
        pytest.param(_InheritingExtraModel, "inherited", 1, id="class-attribute-set-to-none"),
        pytest.param(
            lambda: _ForbiddingOpenAIModel.construct(existing=1), "fresh", 1, id="extra-forbid-built-by-construct"
        ),
    ],
)
def test_set_extra_attribute_matches_setattr(build: Callable[[], BaseModel], name: str, value: object) -> None:
    through_setattr: Final = build()
    through_helper: Final = build()

    expected: Final = _assignment_outcome(through_setattr, lambda: setattr(through_setattr, name, value), name)
    actual: Final = _assignment_outcome(through_helper, lambda: set_extra_attribute(through_helper, name, value), name)

    assert actual == expected


@pytest.mark.parametrize("response_type", [ModelResponse, ModelResponseStream])
def test_hidden_params_raises_attribute_error_once_deleted(
    response_type: type[ModelResponse | ModelResponseStream],
) -> None:
    response: Final = response_type()
    del response._hidden_params

    assert getattr(response, "hidden_params", "fallback") == "fallback"


def _round_trip(response: ModelResponse | ModelResponseStream) -> ModelResponse | ModelResponseStream:
    return pickle.loads(pickle.dumps(response))


@pytest.mark.parametrize("response_type", [ModelResponse, ModelResponseStream])
@pytest.mark.parametrize(
    "rebuild",
    [
        pytest.param(lambda response: response, id="init"),
        pytest.param(lambda response: response.model_copy(), id="model-copy"),
        pytest.param(lambda response: response.model_copy(deep=True), id="deep-copy"),
        pytest.param(_round_trip, id="pickle"),
    ],
)
def test_hidden_params_is_the_stored_dict_on_every_construction_path(
    response_type: type[ModelResponse | ModelResponseStream],
    rebuild: Callable[[ModelResponse | ModelResponseStream], ModelResponse | ModelResponseStream],
) -> None:
    original: Final = response_type()
    original.hidden_params["model_id"] = "deployment-1"
    response: Final = rebuild(original)

    response.hidden_params["api_base"] = "https://example.com"

    assert response.hidden_params is response._hidden_params
    assert get_hidden_params(response) == response._hidden_params
    assert response._hidden_params["api_base"] == "https://example.com"


def test_only_the_firerouter_headers_are_kept_for_a_translated_route():
    from litellm.litellm_core_utils.hidden_params import fireworks_provider_headers
    from litellm.types.utils import ModelResponse

    fireworks_reply = ModelResponse()
    fireworks_reply._hidden_params = {
        "additional_headers": {
            "llm_provider-x-firerouter-served-model": "served-model-1",
            "llm_provider-x-firerouter-trace-id": "trace-1",
            "llm_provider-x-request-id": "request-1",
            "llm_provider-set-cookie": "cookie",
            "x-ratelimit-remaining-requests": "9",
            "request-id": "request-1",
        }
    }
    other_reply = ModelResponse()
    other_reply._hidden_params = {
        "additional_headers": {"llm_provider-x-request-id": "request-2", "x-ratelimit-remaining-requests": "9"}
    }

    assert fireworks_provider_headers(fireworks_reply) == {
        "llm_provider-x-firerouter-served-model": "served-model-1",
        "llm_provider-x-firerouter-trace-id": "trace-1",
    }
    assert fireworks_provider_headers(other_reply) == {}
