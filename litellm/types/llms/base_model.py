import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, RootModel

from litellm.constants import DEFER_PYDANTIC_BUILD

_SCHEMA_BUILD_LOCK: Final = threading.RLock()
_RootT = TypeVar("_RootT")


class LiteLLMBaseModel(BaseModel):
    model_config = ConfigDict(defer_build=DEFER_PYDANTIC_BUILD)

    if TYPE_CHECKING:

        def __init__(self, /, **data: object) -> None: ...

    @classmethod
    def model_rebuild(
        cls,
        *,
        force: bool = False,
        raise_errors: bool = True,
        _parent_namespace_depth: int = 2,
        _types_namespace: Mapping[str, object] | None = None,
    ) -> bool | None:
        with _SCHEMA_BUILD_LOCK:
            # Reading a caller frame can mutate an earlier locals() snapshot on Python < 3.13.
            # Only consult it for names the model could not resolve on its own.
            retry_with_caller: Final = _types_namespace is None and _parent_namespace_depth > 0
            result: Final = super().model_rebuild(
                force=force,
                raise_errors=raise_errors and not retry_with_caller,
                _parent_namespace_depth=0,
                _types_namespace=_types_namespace,
            )
            if result is False and retry_with_caller:
                return super().model_rebuild(
                    force=force,
                    raise_errors=raise_errors,
                    _parent_namespace_depth=_parent_namespace_depth + 1,
                )
            return result

    def model_post_init(self, context: object, /) -> None:
        # Instances built by a parent's validator or by model_construct skip this class's own
        # first-use build, leaving a MockValSer that fails when the instance is serialized as Any
        # TODO: drop once pydantic ships a fix for https://github.com/pydantic/pydantic/issues/13647
        model = type(self)
        if not model.__pydantic_complete__:
            model.model_rebuild(raise_errors=False)

    def __setstate__(self, state: Mapping[str, object]) -> None:
        if not type(self).__pydantic_complete__:
            type(self).model_rebuild(raise_errors=False)
        super().__setstate__({**state})


class LiteLLMRootModel(RootModel[_RootT], Generic[_RootT]):  # frozen-ok: Interactions roots are mutable public types
    model_config = ConfigDict(defer_build=DEFER_PYDANTIC_BUILD)

    @classmethod
    def model_rebuild(
        cls,
        *,
        force: bool = False,
        raise_errors: bool = True,
        _parent_namespace_depth: int = 2,
        _types_namespace: Mapping[str, object] | None = None,
    ) -> bool | None:
        with _SCHEMA_BUILD_LOCK:
            return super().model_rebuild(
                force=force,
                raise_errors=raise_errors,
                _parent_namespace_depth=0,
                _types_namespace=_types_namespace,
            )

    def model_post_init(self, context: object, /) -> None:
        if not type(self).__pydantic_complete__:
            type(self).model_rebuild(raise_errors=False)

    def __setstate__(self, state: Mapping[str, object]) -> None:
        if not type(self).__pydantic_complete__:
            type(self).model_rebuild(raise_errors=False)
        super().__setstate__({**state})
