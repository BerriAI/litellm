import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping, set_item
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


def _reasoning_text_inputs(texts: Sequence[str], model: object) -> GenericGuardrailAPIInputs:
    return (
        GenericGuardrailAPIInputs(texts=list(texts), model=model)
        if isinstance(model, str) and model
        else GenericGuardrailAPIInputs(texts=list(texts))
    )


async def _guardrailed_reasoning_texts(
    texts: tuple[str, ...],
    model: object,
    guardrail_to_apply: "CustomGuardrail",
    litellm_logging_obj: "LiteLLMLoggingObj | None",
    request_data: dict[str, object],  # mutable-ok: apply_guardrail takes the shared request payload dict
) -> Sequence[str]:
    guardrailed: Final = await guardrail_to_apply.apply_guardrail(
        inputs=_reasoning_text_inputs(texts, model),
        request_data=request_data,
        input_type="response",
        logging_obj=litellm_logging_obj,
    )
    return guardrailed.get("texts") or texts


async def _scan_reasoning_batch(
    batch: tuple[str, ...], scan: Callable[[tuple[str, ...]], Awaitable[Sequence[str]]]
) -> tuple[str, ...]:
    texts: Final = await scan(batch)
    if len(texts) == len(batch) or len(batch) == 1:
        return tuple(texts[: len(batch)])
    single_texts: Final = await asyncio.gather(*(scan((text,)) for text in batch))
    return tuple(guardrailed[0] for guardrailed in single_texts)


async def guardrailed_reasoning_texts(
    texts: Sequence[str],
    model: object,
    guardrail_to_apply: "CustomGuardrail",
    litellm_logging_obj: "LiteLLMLoggingObj | None",
    request_data: dict[str, object],  # mutable-ok: apply_guardrail takes the shared request payload dict
) -> Mapping[str, str]:
    """Each distinct reasoning text and what the guardrail returned for it, scanned in calls of its own.

    A guardrail that scans each text separately gets every distinct text in one call and any other gets one call per
    text. A batch that comes back with a different number of texts is scanned again one text per call.
    """
    distinct_texts: Final = tuple(dict.fromkeys(texts))
    batches: Final = (
        (distinct_texts,)
        if guardrail_to_apply.scans_each_text_separately()
        else tuple((text,) for text in distinct_texts)
    )
    scan: Final = partial(
        _guardrailed_reasoning_texts,
        model=model,
        guardrail_to_apply=guardrail_to_apply,
        litellm_logging_obj=litellm_logging_obj,
        request_data=request_data,
    )
    guardrailed_batches: Final = await asyncio.gather(*(_scan_reasoning_batch(batch, scan) for batch in batches))
    return MappingProxyType(dict(zip(distinct_texts, chain.from_iterable(guardrailed_batches), strict=True)))


def write_reasoning_text(holder: object, field: str, text: str) -> None:
    fields: Final = as_str_mapping(holder)
    if fields is not None:
        set_item(fields, field, text)
    else:
        setattr(holder, field, text)
