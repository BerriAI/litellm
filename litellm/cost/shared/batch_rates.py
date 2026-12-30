"""The batch rates of a row that sets none of its own, as fields of the row. A cost map row of a provider LiteLLM runs
batches on carries them in the cost map itself; this derives them for every other row, a custom priced deployment first"""

from collections.abc import Mapping
from itertools import chain
from types import MappingProxyType
from typing import Final, NamedTuple

from litellm.cost.shared.rate_keys import get_batch_cost_rates, get_cost_per_unit, get_modality_token_cost_key
from litellm.types.utils import ModelInfo, Usage

BATCH_DISCOUNT: Final = 0.5
_SUFFIX: Final = "_batches"
_INPUT: Final = "input_cost_per_token"
_OUTPUT: Final = "output_cost_per_token"
_CACHE_READ: Final = "cache_read_input_token_cost"
_CACHE_WRITE: Final = "cache_creation_input_token_cost"
_AUDIO_INPUT: Final = "input_cost_per_audio_token"
_CACHED_MODALITIES: Final = ("cache_read_input_audio_token_cost", "cache_read_input_image_token_cost")
_OUTPUT_IMAGE: Final = "output_cost_per_image_token"
_BATCH_PROVIDERS: Final = frozenset(
    {
        "openai",
        "text-completion-openai",
        "azure",
        "azure_text",
        "anthropic",
        "bedrock",
        "bedrock_converse",
        "bedrock_mantle",
        "gemini",
        "mistral",
        "xai",
    }
)
_BATCH_PROVIDER_PREFIX: Final = "vertex_ai"
_OWN_RATES: Final = (
    _CACHE_READ,
    _CACHE_WRITE,
    _AUDIO_INPUT,
    *_CACHED_MODALITIES,
    "input_cost_per_image_token",
    "input_cost_per_video_token",
    _OUTPUT_IMAGE,
)
_DIRECTIONS: Final = (
    (_INPUT, ("input_cost_per_", "cache_read_input_", "cache_creation_input_")),
    (_OUTPUT, ("output_cost_per_",)),
)


class DerivedRate(NamedTuple):
    rate: float
    discounted_field: str


def takes_batches(row: Mapping[str, object]) -> bool:
    """Whether ``row`` is a cost map row of a provider LiteLLM runs batches on, so it carries its own batch rates"""
    provider: Final = row.get("litellm_provider")
    return isinstance(provider, str) and (provider in _BATCH_PROVIDERS or provider.startswith(_BATCH_PROVIDER_PREFIX))


def _rate(row: Mapping[str, object], field: str) -> float | None:
    return get_cost_per_unit(row, field, None)  # pyright: ignore[reportArgumentType]  # reads a row by key


def flat_batch_field(batch_field: str) -> str:
    """``batch_field`` without its long-context threshold, any field that is not a batch rate unchanged"""
    if not batch_field.endswith(_SUFFIX):
        return batch_field
    return f"{batch_field.removesuffix(_SUFFIX).partition('_above_')[0]}{_SUFFIX}"


def carries_half_of_its_real_time_rate(row: Mapping[str, object], batch_field: str) -> bool:
    """Whether the batch rate ``row`` carries in ``batch_field`` is only the discount of its real-time rate, zero when
    it has none, so a price set over that real-time rate discounts the same way"""
    return _rate(row, batch_field) == (_rate(row, batch_field.removesuffix(_SUFFIX)) or 0.0) * BATCH_DISCOUNT


def _discounted(row: Mapping[str, object], fields: tuple[str, ...]) -> Mapping[str, DerivedRate]:
    return {
        f"{field}{_SUFFIX}": DerivedRate(rate * BATCH_DISCOUNT, field)
        for field in fields
        if row.get(f"{field}{_SUFFIX}") is None and (rate := _rate(row, field)) is not None
    }


def _audio_tiers(row: Mapping[str, object]) -> tuple[str, ...]:
    if row.get(f"{_AUDIO_INPUT}{_SUFFIX}") is not None:
        return ()
    return tuple(field for field in row if field.startswith(f"{_AUDIO_INPUT}_above_") and field.endswith("_tokens"))


def _set_input_rates(row: Mapping[str, object]) -> Mapping[str, DerivedRate]:
    return _discounted(row, (_AUDIO_INPUT, *_audio_tiers(row)))


def _input_rates(row: Mapping[str, object]) -> Mapping[str, DerivedRate]:
    if row.get(f"{_INPUT}{_SUFFIX}") is not None:
        return _set_input_rates(row)
    input_rate: Final = _rate(row, _INPUT)
    if input_rate is None:
        return {}
    batch_input: Final = DerivedRate(input_rate * BATCH_DISCOUNT, _INPUT)
    return {
        **(
            {f"{_AUDIO_INPUT}{_SUFFIX}": batch_input}
            if _rate(row, _AUDIO_INPUT) is not None and row.get(f"{_AUDIO_INPUT}{_SUFFIX}") is None
            else {}
        ),
        **(
            {f"{_CACHE_READ}{_SUFFIX}": DerivedRate(0.0, _CACHE_READ)}
            if _rate(row, _CACHE_READ) is None and row.get(f"{_CACHE_READ}{_SUFFIX}") is None
            else {}
        ),
        **_discounted(row, (_INPUT, _CACHE_READ, _CACHE_WRITE, *_CACHED_MODALITIES)),
    }


def _output_rates(row: Mapping[str, object]) -> Mapping[str, DerivedRate]:
    return _discounted(row, (_OUTPUT, _OUTPUT_IMAGE))


def derived_batch_rates(row: Mapping[str, object], *, input_rate_is_set: bool = False) -> Mapping[str, DerivedRate]:
    """Each batch rate ``row`` leaves unset and a batch on it bills, with the standard field it is discounted from.
    A row with no batch input rate bills every input token kind at the discount, audio at the text rate and a cache
    read it has no rate for at zero. A row with one keeps its standard cache rates and discounts only audio, and
    ``input_rate_is_set`` says a long-context batch input rate of the row is the one in force. A row whose
    token rates, batch ones included, are all zero carries none, since ``get_model_info`` fills an unpriced row's rates with zero"""
    derived: Final = {**(_set_input_rates(row) if input_rate_is_set else _input_rates(row)), **_output_rates(row)}
    is_priced: Final = any(
        (
            *(_rate(row, field) for field in (_INPUT, _OUTPUT)),
            *(rate.rate for rate in derived.values()),
            *(_rate(row, field) for field in row if field.endswith(_SUFFIX)),
        )
    )
    return MappingProxyType(derived if is_priced else {})


def with_batch_rates(model_info: ModelInfo, *, input_rate_is_set: bool = False) -> ModelInfo:
    derived: Final = derived_batch_rates(model_info, input_rate_is_set=input_rate_is_set)
    if not derived:
        return model_info
    return {**model_info, **{field: rate.rate for field, rate in derived.items()}}  # pyright: ignore[reportReturnType]  # batch rate fields of ModelInfo


def batch_text_rates(
    row: Mapping[str, object], prompt_tokens: int, custom_llm_provider: str | None
) -> tuple[float | None, float | None]:
    """The rates a batch bills the text tokens of a ``prompt_tokens`` prompt at, fresh first and cached second, as the
    batch cost calculator resolves them for a row that sets its own input or output price"""
    model_info: Final[ModelInfo] = row  # pyright: ignore[reportAssignmentType]  # reads a row by key, as _rate does
    usage: Final = Usage(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens)
    priced: Final = with_batch_rates(
        model_info, input_rate_is_set=get_batch_cost_rates(model_info, usage, custom_llm_provider).input is not None
    )
    rates: Final = get_batch_cost_rates(priced, usage, custom_llm_provider)
    cache_read: Final = (
        get_cost_per_unit(
            priced, get_modality_token_cost_key(priced, "cache_read_input_token_cost", prompt_tokens), None
        )
        if rates.cache_read is None
        else rates.cache_read
    )
    return rates.input, cache_read


def own_batch_rates(custom: Mapping[str, object], row: Mapping[str, object] | None) -> Mapping[str, DerivedRate]:
    """The batch rate of each price ``custom`` sets over the cost map ``row`` with no batch rate of its own, the
    discount of that price. A custom price wins over the cost map, so these replace the batch rates ``row`` carries.
    A price equal to the one ``row`` carries is the cost map's, lent to ``custom``, and keeps the batch rate of
    ``row``. A flat input or output rate is not here, since setting one takes the whole direction"""
    published: Final = row or {}
    return MappingProxyType(
        {
            field: rate
            for field, rate in _discounted(custom, _OWN_RATES).items()
            if _rate(published, rate.discounted_field) != rate.rate / BATCH_DISCOUNT
        }
    )


def _takes(entry: Mapping[str, object], flat: str) -> bool:
    return entry.get(flat) is not None and entry.get(f"{flat}{_SUFFIX}") is None


def _direction_batch_rates(entry: Mapping[str, object], row: Mapping[str, object]) -> Mapping[str, DerivedRate]:
    taken: Final = tuple(chain.from_iterable(prefixes for flat, prefixes in _DIRECTIONS if _takes(entry, flat)))
    if not any(field.startswith(taken) and field.endswith(_SUFFIX) and rate is not None for field, rate in row.items()):
        return {}
    merged: Final = {
        **{field: rate for field, rate in row.items() if not field.endswith(_SUFFIX)},
        **{field: rate for field, rate in entry.items() if rate is not None},
    }
    return {
        field: rate
        for field, rate in {**_input_rates(merged), **_output_rates(merged)}.items()
        if field.startswith(taken)
    }


def with_own_batch_rates(entry: Mapping[str, object], row: Mapping[str, object] | None) -> Mapping[str, object]:
    """``entry``, a registration over the cost map ``row``, with the batch rates of the prices it sets written on it,
    so the batch rates ``row`` carries for them give way. A flat input or output rate takes its whole direction, as a
    deployment's own price does. A batch rate ``row`` does not carry is left to be derived when the model info is built"""
    if row is None:
        return entry
    own: Final = {
        **_direction_batch_rates(entry, row),
        **{field: rate for field, rate in own_batch_rates(entry, row).items() if row.get(field) is not None},
    }
    return {**entry, **{field: rate.rate for field, rate in own.items()}} if own else entry
