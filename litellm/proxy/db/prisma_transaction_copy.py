"""The generated ``Prisma._copy`` builds a whole new client per transaction, with one subscripted generic per table.

Every transaction pays for that on the event loop, so the copy made here shares the parent's state and only
rebinds the per-table actions to the new client.
"""

import copy
from functools import cache
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from prisma import Prisma

_COPIED_FLAG: Final = "_Prisma__copied"
_COPY_METHOD: Final = "_copy"


class _TableActions(Protocol):
    _model: type

    def __init__(self, client: object, model: type) -> None: ...


@cache
def _table_action_names(prisma_class: "type[Prisma]") -> tuple[str, ...]:
    return tuple(name for name in prisma_class.__slots__ if name.startswith("litellm_"))


def _transaction_copy(client: "Prisma") -> "Prisma":
    new: Final = copy.copy(client)
    for name in _table_action_names(type(client)):
        actions: _TableActions = getattr(client, name)
        setattr(new, name, type(actions)(new, actions._model))  # pyright: ignore[reportPrivateUsage]  # only handle
    setattr(new, _COPIED_FLAG, True)
    return new


def install_cheap_transaction_copy(prisma_class: "type[Prisma]") -> None:
    setattr(prisma_class, _COPY_METHOD, _transaction_copy)
