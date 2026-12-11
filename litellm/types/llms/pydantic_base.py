from enum import Enum
from typing import Annotated, Final, TypeAlias

from pydantic import ConfigDict, TypeAdapter, ValidatorFunctionWrapHandler, WrapValidator

from litellm.types.llms.base_model import LiteLLMBaseModel

_ATTRIBUTE_VALUE: Final = TypeAdapter(object)


def _str_as_given(value: object, handler: ValidatorFunctionWrapHandler) -> object:
    return value if isinstance(value, str) and not isinstance(value, Enum) else handler(value)


StrAsGiven: TypeAlias = Annotated[str, WrapValidator(_str_as_given)]


class LiteLLMPydanticObjectBase(LiteLLMBaseModel):
    """
    Implements default functions, all pydantic objects should have.
    """

    def json(self, **kwargs):
        try:
            return self.model_dump(**kwargs)
        except Exception:
            # if using pydantic v1
            return self.dict(**kwargs)

    def fields_set(self):
        try:
            return self.model_fields_set
        except Exception:
            # if using pydantic v1
            return self.__fields_set__

    model_config = ConfigDict(protected_namespaces=())


class BaseLiteLLMOpenAIResponseObject(LiteLLMBaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())

    def __getitem__(self, key: str) -> object:
        return _ATTRIBUTE_VALUE.validate_python(self.__dict__[key])

    def get(self, key: str, default: object = None):
        return self.__dict__.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.__dict__

    def items(self):
        return self.__dict__.items()
