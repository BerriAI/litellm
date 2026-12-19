from collections.abc import Mapping, Sequence
from typing import Final, cast  # noqa: TID251  # general_settings is an untyped module global

from typing_extensions import TypeIs  # noqa: TID251  # narrows to object items, which isinstance cannot


def is_mapping(value: object) -> TypeIs[Mapping[object, object]]:  # guard-ok: isinstance decides it, items stay object
    return isinstance(value, Mapping)


def is_list(value: object) -> TypeIs[Sequence[object]]:  # guard-ok: a decoded JSON array is a list, items stay object
    return isinstance(value, (list, tuple))


def general_setting(name: str) -> object:
    from litellm.proxy import proxy_server

    settings: Final = cast(Mapping[str, object], proxy_server.general_settings)  # cast-ok: declared as a bare dict
    return settings.get(name)
