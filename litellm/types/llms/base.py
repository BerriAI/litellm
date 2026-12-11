from enum import Enum  # noqa: F401
from typing import Annotated, Final, TypeAlias  # noqa: F401

from openai._models import BaseModel as OpenAIObject
from pydantic import ConfigDict, TypeAdapter, ValidatorFunctionWrapHandler, WrapValidator  # noqa: F401

from litellm.types.llms.base_model import LiteLLMBaseModel  # noqa: F401

from litellm.types.llms.pydantic_base import (  # noqa: F401
    _ATTRIBUTE_VALUE,
    BaseLiteLLMOpenAIResponseObject,
    LiteLLMPydanticObjectBase,
    StrAsGiven,
    _str_as_given,
)


class HiddenParams(OpenAIObject):
    original_response: str | object | None = None
    model_id: str | None = None  # used in Router for individual deployments
    api_base: str | None = None  # returns api base used for making completion call
    _response_ms: float | None = None
    response_cost: float | None = None

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> object:
        # Allow dictionary-style access to attributes
        return _ATTRIBUTE_VALUE.validate_python(getattr(self, key))

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()

    def model_dump(self, **kwargs):
        # Override model_dump to include private attributes
        data: Final = super().model_dump(**kwargs)
        data["_response_ms"] = self._response_ms
        return data


class CachedTokensDetails(LiteLLMBaseModel):
    text_tokens: int | None = None
    audio_tokens: int | None = None
    image_tokens: int | None = None
