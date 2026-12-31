from collections.abc import Mapping, Sequence
from typing import Final


def router_config_requests_stream_usage(
    request_kwargs: Mapping[str, object], configured_params: Sequence[Mapping[str, object]]
) -> bool:
    if request_kwargs.get("stream") is not True or _sets_its_own_stream_options(request_kwargs):
        return False
    return any(_includes_usage(params.get("stream_options")) for params in configured_params)


def _sets_its_own_stream_options(request_kwargs: Mapping[str, object]) -> bool:
    if "stream_options" not in request_kwargs:
        return False
    requested: Final = request_kwargs["stream_options"]
    return requested is None or isinstance(requested, Mapping)


def _includes_usage(stream_options: object) -> bool:
    match stream_options:
        case {"include_usage": True}:
            return True
        case _:
            return False
