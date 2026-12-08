from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.llms.volcengine.generation_3d import BYTEPLUS_3D, VOLCENGINE_3D, Ark3DConfig
from litellm.types.generation_3d import Detail3D, Generation3D, Generation3DId, OutputFormat3D, Provider3D

_DETAIL: Final[TypeAdapter[Detail3D]] = TypeAdapter(Detail3D)
_FORMAT: Final[TypeAdapter[OutputFormat3D]] = TypeAdapter(OutputFormat3D)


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
    """Submit an image-to-3D task and return its ID without waiting for completion."""
    config, name = _resolve(model)
    try:
        file_format: Final = _FORMAT.validate_python(output_format)
        subdivision: Final = _DETAIL.validate_python(detail)
    except ValidationError as exc:
        raise config.bad_request(
            name, "Use output_format glb, obj, usd, or usdz and detail low, medium, or high"
        ) from exc
    if client is not None:
        return await config.create(
            client, name, image, prompt, file_format, subdivision, api_base, api_key, provider_kwargs
        )
    async with httpx.AsyncClient(timeout=timeout) as transport:
        return await config.create(
            transport, name, image, prompt, file_format, subdivision, api_base, api_key, provider_kwargs
        )


def create_3d_generation(
    model: str,
    *,
    image: str | None = None,
    prompt: str | None = None,
    output_format: OutputFormat3D = "glb",
    detail: Detail3D = "medium",
    **provider_kwargs: object,  # kwargs-ok: The SDK forwards provider-specific create parameters.
) -> Generation3D:
    """Submit an image-to-3D task and return its ID without waiting for completion."""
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
    if client is not None:
        return await config.get(client, job, api_base, api_key)
    async with httpx.AsyncClient(timeout=timeout) as transport:
        return await config.get(transport, job, api_base, api_key)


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
    job: Final = _job(generation_id)
    config: Final = _config(job.provider)
    if client is not None:
        return await config.content(client, job, api_base, api_key)
    async with httpx.AsyncClient(timeout=timeout) as transport:
        return await config.content(transport, job, api_base, api_key)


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
    if client is not None:
        return await config.delete(client, job, api_base, api_key)
    async with httpx.AsyncClient(timeout=timeout) as transport:
        return await config.delete(transport, job, api_base, api_key)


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
