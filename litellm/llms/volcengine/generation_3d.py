from asyncio import wrap_future
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import islice
from json import dumps
from tempfile import TemporaryFile
from threading import BoundedSemaphore, Event
from time import time
from types import MappingProxyType
from typing import Annotated, BinaryIO, Final, Literal
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import httpx
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.cost.shared.model_resolution import raw_cost_map_entry
from litellm.exceptions import APIError, BadRequestError
from litellm.secret_managers.main import get_secret_str
from litellm.types.generation_3d import (
    Detail3D,
    Generation3D,
    Generation3DError,
    Generation3DId,
    Generation3DUsage,
    OutputFormat3D,
    Provider3D,
    Status3D,
)

_TASK_PATH: Final = "/contents/generations/tasks"
_MAX_ASSET_BYTES: Final = 256 * 1024 * 1024
_ASSET_CHUNK_BYTES: Final = 64 * 1024
_TEXT_COMMANDS_FLAG: Final = "ark_3d_text_commands"
_HITEM3D_COMMANDS_FLAG: Final = "ark_3d_hitem3d_commands"
_FLAGS: Final = TypeAdapter(Mapping[str, object])
_SEED3D_FORMATS: Final = frozenset({"glb", "obj", "usd", "usdz"})
_HYPER3D_FORMATS: Final = frozenset({"glb", "obj", "stl", "fbx", "usdz"})
_HYPER3D_COMMANDS: Final = frozenset(
    {
        "material",
        "mesh_mode",
        "quality_override",
        "addons",
        "use_original_alpha",
        "bbox_condition",
        "TAPose",
        "hd_texture",
    }
)
_HITEM3D_FORMAT_CODES: Final = MappingProxyType({"obj": 1, "glb": 2, "stl": 3, "fbx": 4, "usdz": 5})
_HITEM3D_FACES: Final = MappingProxyType({"low": 100_000, "medium": 500_000, "high": 1_000_000})
_HITEM3D_COMMAND_FIELDS: Final = frozenset({"resolution", "request_type", "face"})
_HITEM3D_RESERVED_FIELDS: Final = frozenset({"model", "content", "fileformat", "ff", "multi_images_bit"})
_MAX_CONCURRENT_DOWNLOADS: Final = 4
_downloads: Final = BoundedSemaphore(_MAX_CONCURRENT_DOWNLOADS)
_extractors: Final = ThreadPoolExecutor(max_workers=_MAX_CONCURRENT_DOWNLOADS, thread_name_prefix="3d-extract")


class _Hitem3DCommand(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    resolution: Annotated[Literal["1536", "1536pro"], BeforeValidator(str)] = "1536"
    request_type: Literal[1, 3] = 3
    face: int | None = Field(default=None, ge=100_000, le=2_000_000, strict=True)


class _Created(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class _Content(BaseModel):
    model_config = ConfigDict(frozen=True)

    file_url: str


class _Task(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled", "expired"]
    created_at: int
    content: _Content | None = None
    error: Generation3DError | None = None
    usage: Generation3DUsage | None = None


class _ArkError(BaseModel):
    model_config = ConfigDict(frozen=True)

    error: Generation3DError | None = Field(default=None)


def _status(task: _Task) -> Status3D:
    match task.status:
        case "queued" | "failed" | "cancelled":
            return task.status
        case "running":
            return "in_progress"
        case "succeeded":
            return "completed"
        case "expired":
            return "failed"


def _flagged(provider: str, model: str, flag: str, name_prefix: str) -> bool:
    row: Final = raw_cost_map_entry(f"{provider}/{model}")
    if row is None:
        return model.startswith(name_prefix)
    try:
        return _FLAGS.validate_python(row.get("provider_specific_entry")).get(flag) == 1
    except ValidationError:
        return False


def _image_content(image: str | None) -> tuple[Mapping[str, object], ...]:
    if image is None:
        return ()
    if not image.startswith(("https://", "data:image/")):
        raise ValueError("Pass the image as an https URL or an image data URL")
    return ({"type": "image_url", "image_url": {"url": image}},)


def _seed3d_payload(
    model: str,
    image: str | None,
    prompt: str | None,
    output_format: OutputFormat3D,
    detail: Detail3D,
    options: Mapping[str, object],
) -> Mapping[str, object]:
    if not image:
        raise ValueError("Seed3D requires an image URL or an image data URL")
    if prompt is not None:
        raise ValueError("Seed3D does not accept a text prompt")
    if output_format not in _SEED3D_FORMATS:
        raise ValueError("Seed3D supports output_format glb, obj, usd, or usdz")
    if options.keys() & {"model", "content", "file_format", "subdivision_level"}:
        raise ValueError("Use the unified 3D fields instead of overriding Ark's generation fields")
    return {
        **options,
        "model": model,
        "content": _image_content(image),
        "file_format": output_format,
        "subdivision_level": detail,
    }


def _hyper3d_payload(
    model: str,
    image: str | None,
    prompt: str | None,
    output_format: OutputFormat3D,
    detail: Detail3D,
    options: Mapping[str, object],
) -> Mapping[str, object]:
    if not image and not prompt:
        raise ValueError("Hyper3D requires an image, a text prompt, or both")
    if prompt and "--" in prompt:
        raise ValueError("Pass Hyper3D parameters as provider options instead of -- commands in the prompt")
    if output_format not in _HYPER3D_FORMATS:
        raise ValueError("Hyper3D supports output_format glb, obj, stl, fbx, or usdz")
    if options.keys() & {"model", "content", "fileformat", "ff", "subdivisionlevel", "sl"}:
        raise ValueError("Use the unified 3D fields instead of overriding Ark's generation fields")
    if any(isinstance(value, str) and "--" in value for name, value in options.items() if name in _HYPER3D_COMMANDS):
        raise ValueError("Hyper3D provider options cannot contain -- commands")
    commands: Final = {
        "fileformat": output_format,
        "subdivisionlevel": detail,
        **{name: value for name, value in options.items() if name in _HYPER3D_COMMANDS},
    }
    text: Final = " ".join(
        (
            *((prompt,) if prompt else ()),
            *(
                f"--{name} {value if isinstance(value, str) else dumps(value, separators=(',', ':'))}"
                for name, value in commands.items()
            ),
        )
    )
    return {
        **{name: value for name, value in options.items() if name not in _HYPER3D_COMMANDS},
        "model": model,
        "content": ({"type": "text", "text": text}, *_image_content(image or None)),
    }


def _hitem3d_payload(
    model: str,
    image: str | None,
    prompt: str | None,
    output_format: OutputFormat3D,
    detail: Detail3D,
    options: Mapping[str, object],
) -> Mapping[str, object]:
    if not image or not image.startswith("https://"):
        raise ValueError("Hitem3D requires an image URL")
    if prompt is not None:
        raise ValueError("Hitem3D does not accept a text prompt")
    format_code: Final = _HITEM3D_FORMAT_CODES.get(output_format)
    if format_code is None:
        raise ValueError("Hitem3D supports output_format glb, obj, stl, fbx, or usdz")
    if options.keys() & _HITEM3D_RESERVED_FIELDS:
        raise ValueError("Use the unified 3D fields instead of overriding Ark's generation fields")
    try:
        command: Final = _Hitem3DCommand.model_validate(
            {key: value for key, value in options.items() if key in _HITEM3D_COMMAND_FIELDS}
        )
    except ValidationError as exc:
        raise ValueError(
            "Hitem3D accepts resolution 1536 or 1536pro, request_type 1 or 3, and face 100000 to 2000000"
        ) from exc
    face: Final = command.face if command.face is not None else _HITEM3D_FACES[detail]
    text: Final = (
        f"--resolution {command.resolution} --request_type {command.request_type} --ff {format_code} --face {face}"
    )
    return {
        **{key: value for key, value in options.items() if key not in _HITEM3D_COMMAND_FIELDS},
        "model": model,
        "content": ({"type": "text", "text": text}, *_image_content(image)),
    }


def _payload_builder(
    provider: str, model: str
) -> Callable[[str, str | None, str | None, OutputFormat3D, Detail3D, Mapping[str, object]], Mapping[str, object]]:
    if _flagged(provider, model, _HITEM3D_COMMANDS_FLAG, "hitem3d-"):
        return _hitem3d_payload
    return _hyper3d_payload if _flagged(provider, model, _TEXT_COMMANDS_FLAG, "hyper3d-") else _seed3d_payload


@dataclass(frozen=True, slots=True)
class Ark3DConfig:
    provider: Provider3D
    base_url: str
    api_key_variables: tuple[str, ...]

    def credentials(self, api_base: str | None, api_key: str | None, model: str) -> tuple[str, str]:
        base: Final = api_base.rstrip("/") if api_base else self.base_url
        configured_keys: Final = (get_secret_str(variable) for variable in self.api_key_variables)
        key: Final = api_key or (
            next((value for value in configured_keys if value), None) if base == self.base_url else None
        )
        if not key:
            raise self.bad_request(
                model, f"Pass api_key or set {', '.join(self.api_key_variables)} for the default API base"
            )
        tasks_url: Final = base if base.endswith(_TASK_PATH) else base + _TASK_PATH
        return tasks_url, key

    def bad_request(self, model: str, message: str) -> BadRequestError:
        return BadRequestError(message=message, model=model, llm_provider=self.provider)

    def upstream_error(self, model: str, message: str, status: int = 502) -> APIError:
        return APIError(status_code=status, message=message, model=model, llm_provider=self.provider)

    async def _request(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        api_key: str,
        model: str,
        payload: Mapping[str, object] | None = None,
    ) -> bytes:
        try:
            response: Final = await client.request(
                method, url, headers={"Authorization": f"Bearer {api_key}"}, json=payload, follow_redirects=False
            )
        except httpx.RequestError as exc:
            raise self.upstream_error(model, "Could not reach the Ark task API") from exc
        if response.is_success:
            return response.content
        try:
            parsed: Final = _ArkError.model_validate_json(response.content)
        except ValidationError:
            raise self.upstream_error(model, "Ark rejected the 3D task request", response.status_code) from None
        error: Final = parsed.error
        message: Final = f"{error.code}: {error.message}" if error else "Ark rejected the 3D task request"
        raise self.upstream_error(model, message, response.status_code)

    def payload(
        self,
        model: str,
        image: str | None,
        prompt: str | None,
        output_format: OutputFormat3D,
        detail: Detail3D,
        provider_options: Mapping[str, object],
    ) -> Mapping[str, object]:
        build: Final = _payload_builder(self.provider, model)
        try:
            return build(model, image, prompt, output_format, detail, provider_options)
        except ValueError as exc:
            raise self.bad_request(model, str(exc)) from exc

    async def create(
        self,
        client: httpx.AsyncClient,
        model: str,
        image: str | None,
        prompt: str | None,
        output_format: OutputFormat3D,
        detail: Detail3D,
        api_base: str | None,
        api_key: str | None,
        provider_options: Mapping[str, object],
    ) -> Generation3D:
        payload: Final = self.payload(model, image, prompt, output_format, detail, provider_options)
        url, key = self.credentials(api_base, api_key, model)
        raw: Final = await self._request(client, "POST", url, key, model, payload)
        try:
            created: Final = _Created.model_validate_json(raw)
            job: Final = Generation3DId(
                upstream_id=created.id,
                provider=self.provider,
                model=model,
                output_format=output_format,
                created_at=int(time()),
            )
        except ValidationError as exc:
            raise self.upstream_error(model, "Ark returned an invalid 3D task ID") from exc
        return Generation3D(
            id=job.encode(),
            status="queued",
            model=f"{self.provider}/{model}",
            output_format=output_format,
            created_at=job.created_at,
        )

    async def _get_task(self, client: httpx.AsyncClient, job: Generation3DId, url: str, key: str) -> _Task:
        raw: Final = await self._request(client, "GET", f"{url}/{job.upstream_id}", key, job.model)
        try:
            task: Final = _Task.model_validate_json(raw)
        except ValidationError as exc:
            raise self.upstream_error(job.model, "Ark returned an invalid 3D task") from exc
        if task.id != job.upstream_id:
            raise self.upstream_error(job.model, "Ark returned the wrong 3D task")
        return task

    def _result(self, job: Generation3DId, task: _Task) -> Generation3D:
        return Generation3D(
            id=job.encode(),
            status=_status(task),
            model=f"{self.provider}/{job.model}",
            output_format=job.output_format,
            created_at=task.created_at,
            error=task.error,
            usage=task.usage,
        )

    async def get(
        self, client: httpx.AsyncClient, job: Generation3DId, api_base: str | None, api_key: str | None
    ) -> Generation3D:
        url, key = self.credentials(api_base, api_key, job.model)
        return self._result(job, await self._get_task(client, job, url, key))

    async def delete(
        self, client: httpx.AsyncClient, job: Generation3DId, api_base: str | None, api_key: str | None
    ) -> Generation3D:
        url, key = self.credentials(api_base, api_key, job.model)
        task: Final = await self._get_task(client, job, url, key)
        if task.status == "cancelled":
            return self._result(job, task)
        if task.status == "running":
            raise self.upstream_error(job.model, "A running 3D generation cannot be cancelled", 409)
        await self._request(client, "DELETE", f"{url}/{job.upstream_id}", key, job.model)
        return self._result(job, task.model_copy(update={"status": "cancelled"}) if task.status == "queued" else task)

    async def content(
        self,
        client: httpx.AsyncClient,
        job: Generation3DId,
        api_base: str | None,
        api_key: str | None,
        on_complete: Callable[[Generation3D], None] | None = None,
    ) -> bytes:
        url, key = self.credentials(api_base, api_key, job.model)
        task: Final = await self._get_task(client, job, url, key)
        if task.status != "succeeded":
            raise self.upstream_error(job.model, "3D generation content is not ready", 409)
        if on_complete is not None:
            on_complete(self._result(job, task))
        if task.content is None:
            raise self.upstream_error(job.model, "3D generation content is not ready", 409)
        download_url: Final = httpx.URL(task.content.file_url)
        trusted_host: Final = download_url.host.endswith((".volces.com", ".bytepluses.com"))
        if not trusted_host or download_url.scheme != "https" or download_url.userinfo:
            raise self.upstream_error(job.model, "Ark returned an untrusted 3D content URL")
        if download_url.port not in (None, 443):
            raise self.upstream_error(job.model, "Ark returned an untrusted 3D content URL")
        if not _downloads.acquire(blocking=False):
            raise self.upstream_error(job.model, "Too many 3D downloads are in progress, retry shortly", 429)
        return await self._download_model(client, download_url, job)

    async def _download_model(self, client: httpx.AsyncClient, download_url: httpx.URL, job: Generation3DId) -> bytes:
        handed_to_worker: Final = Event()
        try:
            async with client.stream("GET", download_url, follow_redirects=False) as response:
                response.raise_for_status()
                with TemporaryFile(mode="w+b") as archive:
                    async for chunk in response.aiter_bytes(chunk_size=_ASSET_CHUNK_BYTES):
                        if archive.tell() + len(chunk) > _MAX_ASSET_BYTES:
                            raise self.upstream_error(job.model, "Ark's 3D archive is too large")
                        _ = archive.write(chunk)
                    extraction: Final = _extractors.submit(_model_from_archive, archive, job.output_format)
                    extraction.add_done_callback(lambda _: _downloads.release())
                    handed_to_worker.set()
                    return await wrap_future(extraction)
        except (httpx.HTTPError, OSError, BadZipFile, ValueError, RuntimeError) as exc:
            raise self.upstream_error(job.model, "Could not read Ark's 3D output archive") from exc
        finally:
            if not handed_to_worker.is_set():
                _downloads.release()


def _model_from_archive(archive: BinaryIO, output_format: OutputFormat3D) -> bytes:
    with ZipFile(archive) as files:
        assets: Final = tuple(info for info in files.infolist() if info.filename.lower().endswith(f".{output_format}"))
        if len(assets) != 1 or assets[0].file_size > _MAX_ASSET_BYTES:
            raise ValueError("Expected one 3D model of the requested format")
        if assets[0].compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise ValueError("The 3D archive uses an unsupported compression method")
        with files.open(assets[0]) as model, BytesIO() as data:
            for chunk in islice(
                iter(lambda: model.read(_ASSET_CHUNK_BYTES), b""), _MAX_ASSET_BYTES // _ASSET_CHUNK_BYTES + 1
            ):
                _ = data.write(chunk)
            if data.tell() > _MAX_ASSET_BYTES or model.read(1):
                raise ValueError("The 3D model is too large")
            return data.getvalue()


VOLCENGINE_3D: Final = Ark3DConfig(
    "volcengine", "https://ark.cn-beijing.volces.com/api/v3", ("ARK_API_KEY", "VOLCENGINE_API_KEY")
)
BYTEPLUS_3D: Final = Ark3DConfig("byteplus", "https://ark.ap-southeast.bytepluses.com/api/v3", ("BYTEPLUS_API_KEY",))
