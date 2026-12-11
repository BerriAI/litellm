import types
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx
from httpx._types import RequestFiles

from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.responses.main import *
from litellm.types.generic_litellm_params import GenericLiteLLMParams
from litellm.types.utils import FileTypes

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.utils import ImageResponse as _ImageResponse

    from ..chat.transformation import BaseLLMException as _BaseLLMException

    LiteLLMLoggingObj = _LiteLLMLoggingObj
    BaseLLMException = _BaseLLMException
    ImageResponse = _ImageResponse
else:
    LiteLLMLoggingObj = Any
    BaseLLMException = Any
    ImageResponse = Any


class BaseImageEditConfig(ABC):
    def __init__(self):
        pass

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("__")
            and not k.startswith("_abc")
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                ),
            )
            and v is not None
        }

    @abstractmethod
    def get_supported_openai_params(self, model: str) -> list[str]:
        pass

    @abstractmethod
    def map_openai_params(
        self,
        image_edit_optional_params: ImageEditOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        pass

    @abstractmethod
    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: dict[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        return {}

    @abstractmethod
    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        if api_base is None:
            raise ValueError("api_base is required")
        return api_base

    @abstractmethod
    def transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> tuple[dict[str, object], RequestFiles]:
        pass

    async def async_transform_image_edit_request(
        self,
        model: str,
        prompt: str | None,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[dict[str, object], RequestFiles]:
        return self.transform_image_edit_request(
            model=model,
            prompt=prompt,
            image=image,
            image_edit_optional_request_params=dict(image_edit_optional_request_params),
            litellm_params=litellm_params,
            headers=dict(headers),
        )

    def finalize_image_edit_request_data(self, data: dict[str, object], resolved_request_url: str) -> dict[str, object]:
        """
        Last pass on the request dict after ``transform_image_edit_request``, using the
        exact URL string used for the HTTP POST (same as ``get_complete_url`` output).

        The handler sends this dict as ``data=`` for multipart providers or ``json=``
        for JSON-only providers; default implementation returns ``data`` unchanged.
        """
        return data

    @abstractmethod
    def transform_image_edit_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ImageResponse:
        pass

    def get_request_count(self, model: str, image_edit_optional_request_params: Mapping[str, object]) -> int:
        """
        Number of identical upstream requests the handler sends and merges into one response.

        Override for providers that return one image per call, so a caller's `n` still yields `n` images.
        """
        return 1

    def get_native_response_format(self, model: str) -> Literal["b64_json", "url"] | None:
        """
        The only `response_format` this provider ever returns, so a caller asking for it is already satisfied.
        """
        return None

    def use_multipart_form_data(self) -> bool:
        """
        Return True if the provider uses multipart/form-data for image edit requests.
        Return False if the provider uses JSON requests.

        Default is True for backwards compatibility with OpenAI-style providers.
        """
        return True

    def uses_json_body(
        self,
        image: FileTypes | Sequence[FileTypes | None] | None,
        image_edit_optional_request_params: Mapping[str, object],
    ) -> bool:
        return not self.use_multipart_form_data()

    def get_error_class(
        self, error_message: str, status_code: int, headers: Union[dict[str, object], httpx.Headers]
    ) -> BaseLLMException:
        from ..chat.transformation import BaseLLMException

        raise BaseLLMException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
