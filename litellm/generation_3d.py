from collections.abc import Callable
from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy transport options are untyped
)
from litellm.llms.volcengine.generation_3d import BYTEPLUS_3D, VOLCENGINE_3D, Ark3DConfig
from litellm.types.generation_3d import Detail3D, Generation3D, Generation3DId, OutputFormat3D, Provider3D

_DETAIL: Final[TypeAdapter[Detail3D]] = TypeAdapter(Detail3D)
_FORMAT: Final[TypeAdapter[OutputFormat3D]] = TypeAdapter(OutputFormat3D)


def _transport(provider: Provider3D, timeout: float | httpx.Timeout) -> httpx.AsyncClient:
    return get_async_httpx_client(provider, params={"timeout": timeout, "follow_redirects": False}).client


def _config(provider: Provider3D) -> Ark3DConfig:
    return VOLCENGINE_3D if provider == "volcengine" else BYTEPLUS_3D


def _resolve(model: str) -> tuple[Ark3DConfig, str]:
    provider, _, name = model.partition("/")
    if not name or provider not in ("volcengine", "byteplus"):
        raise BadRequestError(
            message="Use a 3D model prefixed with volcengine/ or byteplus/", model=model, llm_provider=provider
        )
    return _config(provider), name


def _job(generation_id: str) -> Generation3DId:
    try:
        return Generation3DId.decode(generation_id)
    except ValueError as exc:
        raise BadRequestError(message=str(exc), model="", llm_provider="") from exc


async def acreate_3d_generation(
    model: str,
    *,
    image: str | None = None,
    prompt: str | None = None,
    output_format: OutputFormat3D = "glb",
    detail: Detail3D = "medium",
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
    **provider_kwargs: object,  # kwargs-ok: The SDK forwards provider-specific create parameters.
) -> Generation3D:
    """Submit an image-to-3D or text-to-3D task and return its ID without waiting for completion."""
    config, name, file_format, subdivision = _create_arguments(model, output_format, detail)
    return await config.create(
        client or _transport(config.provider, timeout),
        name,
        image,
        prompt,
        file_format,
        subdivision,
        api_base,
        api_key,
        provider_kwargs,
    )


def _create_arguments(
    model: str, output_format: OutputFormat3D, detail: Detail3D
) -> tuple[Ark3DConfig, str, OutputFormat3D, Detail3D]:
    config, name = _resolve(model)
    try:
        return config, name, _FORMAT.validate_python(output_format), _DETAIL.validate_python(detail)
    except ValidationError as exc:
        raise config.bad_request(
            name, "Use output_format glb, obj, usd, usdz, stl, or fbx and detail low, medium, or high"
        ) from exc


def validate_3d_generation(
    model: str,
    *,
    image: str | None = None,
    prompt: str | None = None,
    output_format: OutputFormat3D = "glb",
    detail: Detail3D = "medium",
    **provider_kwargs: object,  # kwargs-ok: The SDK forwards provider-specific create parameters.
) -> None:
    """Raise BadRequestError when the provider would refuse this create request before it is sent."""
    config, name, file_format, subdivision = _create_arguments(model, output_format, detail)
    _ = config.payload(name, image, prompt, file_format, subdivision, provider_kwargs)


def create_3d_generation(
    model: str,
    *,
    image: str | None = None,
    prompt: str | None = None,
    output_format: OutputFormat3D = "glb",
    detail: Detail3D = "medium",
    **provider_kwargs: object,  # kwargs-ok: The SDK forwards provider-specific create parameters.
) -> Generation3D:
    """Submit an image-to-3D or text-to-3D task and return its ID without waiting for completion."""
    return run_async_function(
        acreate_3d_generation,
        model,
        image=image,
        prompt=prompt,
        output_format=output_format,
        detail=detail,
        **provider_kwargs,
    )


async def aget_3d_generation(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
) -> Generation3D:
    job: Final = _job(generation_id)
    config: Final = _config(job.provider)
    return await config.get(client or _transport(job.provider, timeout), job, api_base, api_key)


def get_3d_generation(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
) -> Generation3D:
    return run_async_function(
        aget_3d_generation, generation_id, api_key=api_key, api_base=api_base, timeout=timeout, client=client
    )


async def aget_3d_generation_content(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
) -> bytes:
    return await download_3d_generation(
        generation_id, api_key=api_key, api_base=api_base, timeout=timeout, client=client
    )


async def download_3d_generation(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
    on_complete: Callable[[Generation3D], None] | None = None,
) -> bytes:
    job: Final = _job(generation_id)
    config: Final = _config(job.provider)
    return await config.content(client or _transport(job.provider, timeout), job, api_base, api_key, on_complete)


def get_3d_generation_content(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
) -> bytes:
    return run_async_function(
        aget_3d_generation_content, generation_id, api_key=api_key, api_base=api_base, timeout=timeout, client=client
    )


async def adelete_3d_generation(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
) -> Generation3D:
    job: Final = _job(generation_id)
    config: Final = _config(job.provider)
    return await config.delete(client or _transport(job.provider, timeout), job, api_base, api_key)


def delete_3d_generation(
    generation_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout = 60,
    client: httpx.AsyncClient | None = None,
) -> Generation3D:
    return run_async_function(
        adelete_3d_generation, generation_id, api_key=api_key, api_base=api_base, timeout=timeout, client=client
    )
