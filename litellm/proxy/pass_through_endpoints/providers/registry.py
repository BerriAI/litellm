from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final

from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.provider_bills import Reply, record_bill
from litellm.proxy.pass_through_endpoints.provider_pass_through import ProviderPassThrough
from litellm.proxy.pass_through_endpoints.providers.cohere import COHERE
from litellm.proxy.pass_through_endpoints.providers.fal_ai import FAL_AI

ENTRIES: Final[Mapping[str, ProviderPassThrough]] = MappingProxyType(
    {entry.provider.value: entry for entry in (COHERE, FAL_AI)}
)


def declared_bill(
    custom_llm_provider: str | None,
    url: str,
    read_reply: Callable[[], Reply],
    kwargs: Mapping[str, object],
    start_time: datetime,
    end_time: datetime,
) -> PassThroughEndpointLoggingTypedDict | None:
    """The logged reply when the provider's entry reads the price of its path, else None."""
    entry: Final = ENTRIES.get(custom_llm_provider or "")
    if entry is None:
        return None
    reads: Final = next((reads for reads in entry.bills if reads.reads(url)), None)
    return None if reads is None else record_bill(entry.provider, reads, read_reply(), kwargs, start_time, end_time)
