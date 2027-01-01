"""
Helper functions to handle images passed in messages
"""

import asyncio
import base64
import importlib
import math
import sys
import time
import zlib
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial, reduce
from itertools import accumulate, chain, takewhile, tee
from types import MappingProxyType, ModuleType
from typing import Final, Protocol, TypeVar, runtime_checkable
from urllib.parse import urlparse

import httpx
from httpx import USE_CLIENT_DEFAULT, Response

import litellm
from litellm import verbose_logger
from litellm.caching.caching import InMemoryCache
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, MAX_IMAGE_URL_DOWNLOAD_SIZE_MB, NON_LLM_CONNECTION_TIMEOUT
from litellm.exceptions import ImageFetchError
from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    infer_content_type_from_url_and_content,
)
from litellm.litellm_core_utils.url_utils import SSRFError, async_safe_get, safe_get
from litellm.types.llms.openai import AllMessageValues

MAX_IMGS_IN_MEMORY: Final = 10
MAX_CONCURRENT_REMOTE_MEDIA_FETCHES: Final = 20
_Fetched = TypeVar("_Fetched")
_FETCH_ATTEMPTS: Final = 3

in_memory_cache: Final = InMemoryCache(max_size_in_memory=MAX_IMGS_IN_MEMORY)
pdf_probe_verdicts: Final = InMemoryCache()


def _header_value(response: Response, name: str) -> str | None:
    try:
        return response.headers[name]
    except KeyError:
        return None


def _process_image_response(response: Response, url: str, download_budget: int | None = None) -> str:
    if response.status_code != 200:
        raise litellm.ImageFetchError(
            f"Error: Unable to fetch image from URL. Status code: {response.status_code}, url={url}"
        )

    if download_budget is not None and len(response.content) > download_budget:
        raise litellm.ImageFetchError(f"Image download exceeds the remaining request budget of {download_budget} bytes")

    # Check size before downloading if Content-Length header is present
    content_length: Final = _header_value(response, "Content-Length")
    if content_length is not None:
        size_mb = int(content_length) / (1024 * 1024)
        if size_mb > MAX_IMAGE_URL_DOWNLOAD_SIZE_MB:
            raise litellm.ImageFetchError(
                f"Error: Image size ({size_mb:.2f}MB) exceeds maximum allowed size ({MAX_IMAGE_URL_DOWNLOAD_SIZE_MB}MB). url={url}"
            )

    # Stream download with size checking to prevent downloading huge files
    max_bytes: Final = int(MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * 1024 * 1024)
    image_bytes: Final = bytearray()
    bytes_downloaded = 0

    for chunk in response.iter_bytes(chunk_size=8192):
        bytes_downloaded += len(chunk)
        if bytes_downloaded > max_bytes:
            size_mb = bytes_downloaded / (1024 * 1024)
            raise litellm.ImageFetchError(
                f"Error: Image size ({size_mb:.2f}MB) exceeds maximum allowed size ({MAX_IMAGE_URL_DOWNLOAD_SIZE_MB}MB). url={url}"
            )
        image_bytes.extend(chunk)

    base64_image: Final = base64.b64encode(image_bytes).decode("utf-8")

    try:
        img_type: Final = infer_content_type_from_url_and_content(
            url=url,
            content=bytes(image_bytes),
            current_content_type=_header_value(response, "Content-Type"),
        )
    except ValueError as e:
        raise litellm.ImageFetchError(
            f"Error: Unable to determine image content type from the server's headers, the URL, or the image bytes. url={url}"
        ) from e

    result: Final = f"data:{img_type};base64,{base64_image}"
    in_memory_cache.set_cache(url, result)
    return result


def _attempt_timeouts(timeout: float | httpx.Timeout | None) -> Iterable[float | httpx.Timeout | None]:
    if timeout is None or isinstance(timeout, httpx.Timeout):
        return (timeout,) * _FETCH_ATTEMPTS
    deadline: Final = time.monotonic() + timeout
    return (remaining for _ in range(_FETCH_ATTEMPTS) if (remaining := deadline - time.monotonic()) > 0)


def _rejected_image_fetch(url: str, verdict: SSRFError) -> "litellm.ImageFetchError":
    verbose_logger.warning("Image fetch of %s rejected before any request went out: %s", url, verdict)
    return litellm.ImageFetchError(
        "Error: Unable to fetch image from URL. The proxy could not resolve this host or its URL policy rejected it; "
        f"an admin can check the proxy log and `user_url_allowed_hosts` in litellm_settings. url={url}"
    )


def _base64_bytes(encoded: str) -> int:
    return len(encoded.rstrip("=")) * 3 // 4


def _data_url_bytes(data_url: str) -> int:
    header, _, encoded = data_url.partition(",")
    return len(header.removeprefix("data:").removesuffix(";base64").encode()) + _base64_bytes(encoded)


def _cached_image(url: str, max_bytes: int | None) -> str | None:
    cached: Final[object] = in_memory_cache.get_cache(url)
    if not isinstance(cached, str):
        return None
    if max_bytes is not None and _base64_bytes(cached.partition(",")[2]) > max_bytes:
        raise litellm.ImageFetchError(f"Image download exceeds the remaining request budget of {max_bytes} bytes")
    return cached


async def async_convert_url_to_base64(
    url: str, timeout: float | httpx.Timeout | None = None, *, max_bytes: int | None = None
) -> str:
    if url.startswith("data:") and ";base64," in url:
        return url

    # If MAX_IMAGE_URL_DOWNLOAD_SIZE_MB is 0, block all image downloads
    if MAX_IMAGE_URL_DOWNLOAD_SIZE_MB == 0:
        raise litellm.ImageFetchError(
            f"Error: Image URL download is disabled (MAX_IMAGE_URL_DOWNLOAD_SIZE_MB=0). url={url}"
        )

    cached_result: Final = _cached_image(url, max_bytes)
    if cached_result:
        return cached_result

    client: Final = litellm.module_level_aclient
    for attempt_timeout in _attempt_timeouts(timeout):
        try:
            response = (
                await async_safe_get(client, url, timeout=attempt_timeout)
                if max_bytes is None
                else await async_safe_get(
                    _AsyncBodyPrefixReader(client.client, max_bytes + 1, _wire_cap(max_bytes + 1)),
                    url,
                    timeout=attempt_timeout,
                )
            )
            return _process_image_response(response, url, max_bytes)
        except litellm.ImageFetchError:
            raise
        except SSRFError as e:
            raise _rejected_image_fetch(url, e) from e
        except Exception:
            pass
    raise litellm.ImageFetchError(f"Error: Unable to fetch image from URL after 3 attempts. url={url}")


def convert_url_to_base64(
    url: str, timeout: float | httpx.Timeout | None = None, *, max_bytes: int | None = None, finish_by: float = math.inf
) -> str:
    if url.startswith("data:") and ";base64," in url:
        return url

    # If MAX_IMAGE_URL_DOWNLOAD_SIZE_MB is 0, block all image downloads
    if MAX_IMAGE_URL_DOWNLOAD_SIZE_MB == 0:
        raise litellm.ImageFetchError(
            f"Error: Image URL download is disabled (MAX_IMAGE_URL_DOWNLOAD_SIZE_MB=0). url={url}"
        )

    cached_result: Final = _cached_image(url, max_bytes)
    if cached_result:
        return cached_result

    client: Final = litellm.module_level_client
    for attempt_timeout in _attempt_timeouts(timeout):
        try:
            response = safe_get(
                (client if max_bytes is None else _ImageBodyReader(client.client, max_bytes + 1, finish_by)),
                url,
                timeout=attempt_timeout,
            )
            return _process_image_response(response, url, max_bytes)
        except litellm.ImageFetchError:
            raise
        except SSRFError as e:
            raise _rejected_image_fetch(url, e) from e
        except Exception as e:
            verbose_logger.exception(e)
    raise litellm.ImageFetchError(
        f"Error: Unable to fetch image from URL after 3 attempts. url={url}",
    )


_REMOTE_URL_PREFIXES: Final = ("http://", "https://")
_REMOTE_MEDIA_PLACEHOLDER: Final = "data:image/png;base64,AA=="


@dataclass(frozen=True, slots=True)
class _RemoteImage:
    part: Mapping[str, object]
    image_url: Mapping[str, object] | None
    url: str


@dataclass(frozen=True, slots=True)
class _RemoteFile:
    part: Mapping[str, object]
    file: Mapping[str, object]
    url: str


def _as_mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None  # pyright: ignore[reportUnknownVariableType]  # fields are parsed one by one


def _remote_url(candidate: object) -> str | None:
    return candidate if isinstance(candidate, str) and candidate.startswith(_REMOTE_URL_PREFIXES) else None


_ANTHROPIC_MEDIA_BLOCK_TYPES: Final = frozenset({"document", "image"})


@dataclass(frozen=True, slots=True)
class _RemoteSource:
    part: Mapping[str, object]
    source: Mapping[str, object]
    url: str


@dataclass(frozen=True, slots=True)
class RemoteMedia:
    url: str
    fields: Mapping[str, object]
    part_type: str


_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def inline_every_remote_url(_media: RemoteMedia) -> bool:
    return True


def inline_remote_image_urls(media: RemoteMedia) -> bool:
    return media.part_type == "image_url"


_PDF_MEDIA_TYPES: Final = frozenset({"application/pdf", "application/x-pdf"})
_GENERIC_MEDIA_TYPES: Final = frozenset({"application/octet-stream", "binary/octet-stream"})
_PDF_SIGNATURE: Final = b"%PDF-"
_PDF_SIGNATURE_WINDOW: Final = 1024
_PDF_PROBE_HEADERS: Final = MappingProxyType({"Range": f"bytes=0-{_PDF_SIGNATURE_WINDOW - 1}"})
_PDF_PROBE_STATUSES: Final = frozenset({200, 206})
_PDF_PROBE_FAILURES: Final = (httpx.HTTPError, httpx.InvalidURL, ValueError)
_ASYNC_PDF_PROBE_FAILURES: Final = (*_PDF_PROBE_FAILURES, asyncio.TimeoutError, ImageFetchError)
_PDF_PROBE_VERDICT_TTL: Final = 600
_PDF_PROBE_FAILURE_TTL: Final = 60
_DECODED_BODY_HEADERS: Final = frozenset({"content-encoding", "content-length", "transfer-encoding"})
_BOUNDED_ACCEPT_ENCODING: Final = "gzip"
_CODINGS_NEEDING_A_PACKAGE: Final = frozenset({"br", "zstd"})
_LZW_CODINGS: Final = frozenset({"compress", "x-compress"})
_LZW_MAGIC: Final = b"\x1f\x9d"
_GZIP_OR_ZLIB_WINDOW_BITS: Final = zlib.MAX_WBITS | 32
_RAW_DEFLATE_WINDOW_BITS: Final = -zlib.MAX_WBITS
_COMPRESSION_HEADER_SIZE: Final = 2
_RFC_9659_ZSTD_WINDOW_LOG_MAX: Final = 23
_GZIP_MAGIC: Final = b"\x1f\x8b"
_MAX_FRAMES: Final = 1024
_MAX_WIRE_BYTES_PER_LIMIT_BYTE: Final = 2
_DECODE_CPU_GRACE_SECONDS: Final = 0.25
_MIN_DECODED_BYTES_PER_CPU_SECOND: Final = 50 * 1024 * 1024
_DECODE_INPUT_BYTES: Final = 64 * 1024
_BROTLI_OUTPUT_SLICE_BYTES: Final = 16 * 1024


def _bare_media_type(media_type: str) -> str:
    return media_type.split(";", 1)[0].strip().lower()


def is_pdf_media_type(media_type: str) -> bool:
    return _bare_media_type(media_type) in _PDF_MEDIA_TYPES


def is_unformatted_pdf_link(url: str, image_format: str | None) -> bool:
    lowered: Final = url.lower()
    return not image_format and (urlparse(lowered).path.endswith(".pdf") or lowered.endswith(".pdf"))


def is_unformatted_pdf_link_image(media: RemoteMedia) -> bool:
    image_format: Final = media.fields.get("format")
    return inline_remote_image_urls(media) and is_unformatted_pdf_link(
        media.url, image_format if isinstance(image_format, str) else None
    )


def _named_media_type(response: Response) -> str | None:
    served_type: Final = _bare_media_type(_header_value(response, "Content-Type") or "")
    return served_type if served_type and served_type not in _GENERIC_MEDIA_TYPES else None


def _serves_pdf(response: Response) -> bool:
    if response.status_code not in _PDF_PROBE_STATUSES:
        return False
    named_type: Final = _named_media_type(response)
    if named_type is not None:
        return named_type in _PDF_MEDIA_TYPES
    return _PDF_SIGNATURE in response.content[:_PDF_SIGNATURE_WINDOW]


def _pdf_probe_reads_body(response: Response) -> bool:
    return response.status_code in _PDF_PROBE_STATUSES and _named_media_type(response) is None


def _reads_every_body(_response: Response) -> bool:
    return True


def _signature_window_chunks(chunks: Iterable[bytes], deadline: float) -> Iterator[bytes]:
    reading, counting = tee(chunks)
    read_so_far: Final = chain((0,), accumulate(map(len, counting)))
    still_reading: Final = takewhile(
        lambda total: total < _PDF_SIGNATURE_WINDOW and time.monotonic() < deadline, read_so_far
    )
    return (chunk for _, chunk in zip(still_reading, reading))


def _with_body_prefix(response: Response, prefix: bytes) -> Response:
    return Response(
        response.status_code,
        headers=[(name, value) for name, value in response.headers.multi_items() if name not in _DECODED_BODY_HEADERS],
        content=prefix,
        request=response.request,
    )


@dataclass(frozen=True, slots=True)
class _BodyPrefixReader:
    client: httpx.Client
    deadline: float

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> Response:
        with self.client.stream(
            "GET",
            url,
            headers=headers,
            extensions=extensions,
            follow_redirects=follow_redirects,
            timeout=USE_CLIENT_DEFAULT if timeout is None else timeout,
        ) as response:
            prefix: Final = b"".join(_signature_window_chunks(response.iter_bytes(), self.deadline))
            return _with_body_prefix(response, prefix[:_PDF_SIGNATURE_WINDOW])


@dataclass(frozen=True, slots=True)
class _Decoded:
    data: bytes
    finished: bool


def _identity_prefix(chunk: bytes, limit: int) -> _Decoded:
    return _Decoded(chunk[:limit], finished=False)


def _invalid_body(error: Exception) -> ImageFetchError:
    return ImageFetchError(f"Error: The compressed media body is invalid: {error}")


class _Decompressor(Protocol):
    @property
    def eof(self) -> bool: ...

    @property
    def unused_data(self) -> bytes: ...

    def decompress(self, data: bytes, max_length: int, /) -> bytes: ...


def _decompress_within(decompressor: _Decompressor, invalid: type[Exception], chunk: bytes, limit: int) -> bytes:
    try:
        return decompressor.decompress(chunk, limit)
    except invalid as e:
        raise _invalid_body(e) from e


def _deflate_window_bits(first_chunk: bytes) -> int:
    try:
        zlib.decompressobj(_GZIP_OR_ZLIB_WINDOW_BITS).decompress(first_chunk, 1)
    except zlib.error:
        return _RAW_DEFLATE_WINDOW_BITS
    return _GZIP_OR_ZLIB_WINDOW_BITS


def _inflated_within(decompressor: _Decompressor, chunk: bytes, limit: int) -> _Decoded:
    data: Final = _decompress_within(decompressor, zlib.error, chunk, limit)
    return _Decoded(data, finished=decompressor.eof)


def _inflater(window_bits: int) -> Callable[[bytes, int], _Decoded]:
    return partial(_inflated_within, zlib.decompressobj(window_bits))


def _gunzipper(_first_chunk: bytes) -> Callable[[bytes, int], _Decoded]:
    start: Final = partial(zlib.decompressobj, _GZIP_OR_ZLIB_WINDOW_BITS)
    return _Frames("gzip", "members", start, zlib.error, _GZIP_MAGIC, start())


def _deflater(first_chunk: bytes) -> Callable[[bytes, int], _Decoded]:
    return _inflater(_deflate_window_bits(first_chunk))


class _BrotliDecompressor(Protocol):
    def is_finished(self) -> bool: ...

    def process(self, data: bytes, /, output_buffer_limit: int = -1) -> bytes: ...


@runtime_checkable
class _Brotli(Protocol):
    error: type[Exception]

    def Decompressor(self) -> _BrotliDecompressor: ...


def _brotli_slice(decompressor: _BrotliDecompressor, data: bytes, room: int) -> bytes:
    return decompressor.process(data, output_buffer_limit=min(room, _BROTLI_OUTPUT_SLICE_BYTES))


def _brotli_output(decompressor: _BrotliDecompressor, chunk: bytes, limit: int) -> bytes:
    output: Final = bytearray(_brotli_slice(decompressor, chunk, limit))
    while (
        len(output) < limit
        and not decompressor.is_finished()
        and (drained := _brotli_slice(decompressor, b"", limit - len(output)))
    ):
        output.extend(drained)
    return bytes(output[:limit])


def _unbrotli(decompressor: _BrotliDecompressor, invalid: type[Exception], chunk: bytes, limit: int) -> _Decoded:
    try:
        data: Final = _brotli_output(decompressor, chunk, limit)
    except invalid as e:
        raise _invalid_body(e) from e
    return _Decoded(data, finished=decompressor.is_finished())


def _limits_brotli_output(brotli: _Brotli) -> bool:
    try:
        brotli.Decompressor().process(b"", output_buffer_limit=1)
    except TypeError:
        return False
    return True


def _brotli_layer(brotli: _Brotli) -> Callable[[bytes], Callable[[bytes, int], _Decoded]]:
    return lambda _first_chunk: partial(_unbrotli, brotli.Decompressor(), brotli.error)


def _imported(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _brotli_decoders() -> Callable[[bytes], Callable[[bytes, int], _Decoded]] | None:
    modules: Final = (_imported(name) for name in ("brotli", "brotlicffi"))
    brotli: Final = next(
        (module for module in modules if isinstance(module, _Brotli) and _limits_brotli_output(module)), None
    )
    return None if brotli is None else _brotli_layer(brotli)


@dataclass(slots=True)
class _Frames:
    coding: str
    unit: str
    start: Callable[[], _Decompressor]
    invalid: type[Exception]
    magic: bytes
    frame: _Decompressor
    frames: int = 1
    held: bytes = b""

    def _start_next_frame(self) -> None:
        if self.frames >= _MAX_FRAMES:
            raise litellm.ImageFetchError(
                f"Error: The {self.coding} media body has more than {_MAX_FRAMES} {self.unit}"
            )
        self.frames += 1
        self.frame = self.start()

    def __call__(self, chunk: bytes, limit: int) -> _Decoded:
        decoded: Final = bytearray()
        pending = self.held + chunk  # rebind-ok: the bytes after one frame ends start the next frame
        self.held = b""
        while pending and len(decoded) < limit:
            if self.frame.eof and len(pending) < len(self.magic):
                self.held = pending
                break
            if self.frame.eof and not pending.startswith(self.magic):
                return _Decoded(bytes(decoded), finished=True)
            if self.frame.eof:
                self._start_next_frame()
            decoded.extend(_decompress_within(self.frame, self.invalid, pending, limit - len(decoded)))
            pending = self.frame.unused_data if self.frame.eof else b""
        return _Decoded(bytes(decoded), finished=False)


def _zstd_layer(
    start: Callable[[], _Decompressor], invalid: type[Exception]
) -> Callable[[bytes], Callable[[bytes, int], _Decoded]]:
    return lambda _first_chunk: _Frames("zstd", "frames", start, invalid, b"", start())


def _zstd_decoders() -> Callable[[bytes], Callable[[bytes, int], _Decoded]] | None:
    try:
        if sys.version_info >= (3, 14):
            from compression.zstd import DecompressionParameter, ZstdDecompressor, ZstdError
        else:
            from backports.zstd import DecompressionParameter, ZstdDecompressor, ZstdError
    except ImportError:
        return None
    return _zstd_layer(
        partial(ZstdDecompressor, options={DecompressionParameter.window_log_max: _RFC_9659_ZSTD_WINDOW_LOG_MAX}),
        ZstdError,
    )


def _layer_decoders() -> MappingProxyType[str, Callable[[bytes], Callable[[bytes, int], _Decoded]]]:
    return MappingProxyType(
        {
            coding: decoders
            for coding, decoders in (
                ("gzip", _gunzipper),
                ("x-gzip", _gunzipper),
                ("deflate", _deflater),
                ("br", _brotli_decoders()),
                ("zstd", _zstd_decoders()),
            )
            if decoders is not None
        }
    )


_LAYER_DECODERS: Final = _layer_decoders()


def _lzw_coding(codings: tuple[str, ...], data: bytes) -> str | None:
    lzw: Final = next((coding for coding in codings if coding in _LZW_CODINGS), None)
    return lzw if data.startswith(_LZW_MAGIC) else None


def _undecodable_coding(codings: tuple[str, ...], first_chunk: bytes) -> str | None:
    return _lzw_coding(codings, first_chunk) or next(
        (coding for coding in codings if coding in _CODINGS_NEEDING_A_PACKAGE and coding not in _LAYER_DECODERS), None
    )


def _undecodable(coding: str) -> ImageFetchError:
    return ImageFetchError(
        f"Error: The media body is {coding}-encoded, and no {coding} decoder that limits its output is installed"
    )


def _content_labels(response: Response) -> tuple[str, ...]:
    return tuple(label.lower() for label in response.headers.get_list("content-encoding", split_commas=True))


def _content_codings(response: Response, first_chunk: bytes) -> tuple[str, ...]:
    codings: Final = _content_labels(response)
    undecodable: Final = _undecodable_coding(codings, first_chunk)
    if undecodable is not None:
        raise _undecodable(undecodable)
    return tuple(coding for coding in codings if coding in _LAYER_DECODERS)


def _without_lzw_body(response: Response, decoded: bytes) -> bytes:
    lzw: Final = _lzw_coding(_content_labels(response), decoded)
    if lzw is not None:
        raise _undecodable(lzw)
    return decoded


@dataclass(slots=True)
class _DecodeBudget:
    cpu_seconds: float = 0.0
    decoded_bytes: int = 0

    def __call__(
        self, decode: Callable[[bytes, int], _Decoded], chunk: bytes, limit: int, *, credited: bool = True
    ) -> _Decoded:
        started: Final = time.thread_time()
        decoded: Final = decode(chunk, limit)
        self.cpu_seconds += time.thread_time() - started
        self.decoded_bytes += len(decoded.data) if credited else 0
        if self.cpu_seconds > self._allowed_cpu_seconds():
            raise litellm.ImageFetchError("Error: Decoding the compressed media body took too much CPU time")
        return decoded

    def _allowed_cpu_seconds(self) -> float:
        return _DECODE_CPU_GRACE_SECONDS + self.decoded_bytes / _MIN_DECODED_BYTES_PER_CPU_SECOND


@dataclass(slots=True)
class _WireCap:
    max_wire_bytes: int
    wire_bytes: int = 0

    def __call__(self, chunk: bytes) -> bytes:
        if self.wire_bytes > self.max_wire_bytes:
            raise litellm.ImageFetchError(
                f"Error: The compressed media body is larger than {self.max_wire_bytes} bytes"
            )
        self.wire_bytes += len(chunk)
        return chunk


def _wire_cap(max_bytes: int) -> int:
    return _MAX_WIRE_BYTES_PER_LIMIT_BYTE * max_bytes


def _streaming_decoder(
    codings: tuple[str, ...], first_chunk: bytes, budget: _DecodeBudget
) -> Callable[[bytes, int], _Decoded]:
    match codings:
        case (coding,):
            return partial(budget, _LAYER_DECODERS[coding](first_chunk))
        case _:
            return _identity_prefix


def _decoded_prefix(decode: Callable[[bytes, int], _Decoded], chunks: Iterable[bytes], max_bytes: int) -> bytes:
    body: Final = bytearray()
    for decoded in (decode(chunk, max_bytes - len(body)) for chunk in chunks):
        body.extend(decoded.data)
        if decoded.finished or len(body) >= max_bytes:
            break
    return bytes(body)


class _LayerDecoder(Protocol):
    def __call__(self, data: bytes, coding: str, max_bytes: int, budget: _DecodeBudget, *, credited: bool) -> bytes: ...


def _layer_prefix(data: bytes, coding: str, max_bytes: int, budget: _DecodeBudget, *, credited: bool) -> bytes:
    decode: Final = _LAYER_DECODERS[coding](data)
    slices: Final = (data[start : start + _DECODE_INPUT_BYTES] for start in range(0, len(data), _DECODE_INPUT_BYTES))
    return _decoded_prefix(lambda piece, limit: budget(decode, piece, limit, credited=credited), slices, max_bytes)


def _decoded_layer(data: bytes, coding: str, max_bytes: int, budget: _DecodeBudget, *, credited: bool) -> bytes:
    return data if len(data) >= max_bytes else _layer_prefix(data, coding, max_bytes, budget, credited=credited)


def _decoded_layers(
    codings: tuple[str, ...],
    body: bytes,
    max_bytes: int,
    budget: _DecodeBudget,
    decode_layer: _LayerDecoder = _decoded_layer,
) -> bytes:
    if len(codings) < 2:
        return body
    inner: Final = reduce(
        lambda data, coding: decode_layer(data, coding, max_bytes, budget, credited=False),
        reversed(codings[1:]),
        body,
    )
    return decode_layer(inner, codings[0], max_bytes, budget, credited=True)


def _deadline_after(timeout: float | httpx.Timeout | None) -> float:
    return math.inf if timeout is None or isinstance(timeout, httpx.Timeout) else time.monotonic() + timeout


def _chunks_before(chunks: Iterable[bytes], deadline: float) -> Iterator[bytes]:
    for chunk in chunks:
        if time.monotonic() >= deadline:
            raise litellm.ImageFetchError("Error: The media download did not finish within the request timeout")
        yield chunk


def _batched_reads(chunks: Iterable[bytes], batch_bytes: int) -> Iterator[bytes]:
    batch: Final = bytearray()
    for chunk in chunks:
        batch.extend(chunk)
        if len(batch) >= batch_bytes:
            yield bytes(batch)
            batch.clear()
    if batch:
        yield bytes(batch)


def _leading_bytes(chunks: Iterator[bytes]) -> bytes:
    first: Final = next(chunks, b"")
    return first + next(chunks, b"") if 0 < len(first) < _COMPRESSION_HEADER_SIZE else first


def _body_within(response: Response, max_bytes: int, deadline: float) -> bytes:
    if response.is_stream_consumed:
        return response.content[:max_bytes]
    chunks: Final = map(_WireCap(_wire_cap(max_bytes)), _chunks_before(response.iter_raw(), deadline))
    first: Final = _leading_bytes(chunks)
    codings: Final = _content_codings(response, first)
    budget: Final = _DecodeBudget()
    decode: Final = _streaming_decoder(codings, first, budget)
    reads: Final = chain((first,), _batched_reads(chunks, min(_DECODE_INPUT_BYTES, max_bytes)))
    body: Final = _decoded_prefix(decode, reads, max_bytes)
    return _without_lzw_body(response, _decoded_layers(codings, body, max_bytes, budget))


@dataclass(frozen=True, slots=True)
class _ImageBodyReader:
    client: httpx.Client
    max_bytes: int
    deadline: float

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> Response:
        with self.client.stream(
            "GET",
            url,
            headers={**(headers or {}), "Accept-Encoding": _BOUNDED_ACCEPT_ENCODING},
            follow_redirects=follow_redirects,
            timeout=USE_CLIENT_DEFAULT if timeout is None else timeout,
            extensions=extensions,
        ) as response:
            return _with_body_prefix(response, _body_within(response, self.max_bytes, self.deadline))


async def _starting_with(first: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    yield first
    async for chunk in rest:
        yield chunk


async def _async_batched_reads(chunks: AsyncIterator[bytes], batch_bytes: int) -> AsyncIterator[bytes]:
    batch: Final = bytearray()
    async for chunk in chunks:
        batch.extend(chunk)
        if len(batch) >= batch_bytes:
            yield bytes(batch)
            batch.clear()
    if batch:
        yield bytes(batch)


async def _async_leading_bytes(chunks: AsyncIterator[bytes]) -> bytes:
    first: Final = await anext(chunks, b"")
    return first + await anext(chunks, b"") if 0 < len(first) < _COMPRESSION_HEADER_SIZE else first


async def _async_decoded_prefix(
    response: Response, max_bytes: int, max_wire_bytes: int, decode_layer: _LayerDecoder
) -> bytes:
    wire_cap: Final = _WireCap(max_wire_bytes)
    chunks: Final = (wire_cap(chunk) async for chunk in response.aiter_raw())
    first: Final = await _async_leading_bytes(chunks)
    codings: Final = _content_codings(response, first)
    budget: Final = _DecodeBudget()
    decode: Final = _streaming_decoder(codings, first, budget)
    reads: Final = _starting_with(first, _async_batched_reads(chunks, min(_DECODE_INPUT_BYTES, max_bytes)))
    body: Final = bytearray()
    async for decoded in (decode(chunk, max_bytes - len(body)) async for chunk in reads):
        body.extend(decoded.data)
        if decoded.finished or len(body) >= max_bytes:
            break
    return _without_lzw_body(response, _decoded_layers(codings, bytes(body), max_bytes, budget, decode_layer))


@dataclass(frozen=True, slots=True)
class _AsyncBodyPrefixReader:
    client: httpx.AsyncClient
    max_bytes: int
    max_wire_bytes: int
    reads_body: Callable[[Response], bool] = _reads_every_body
    decode_layer: _LayerDecoder = _decoded_layer

    async def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        follow_redirects: bool = False,
        timeout: float | httpx.Timeout | None = None,
        max_response_bytes: int | None = None,
        extensions: Mapping[str, object] | None = None,
    ) -> Response:
        async with self.client.stream(
            "GET",
            url,
            headers={**(headers or {}), "Accept-Encoding": _BOUNDED_ACCEPT_ENCODING},
            follow_redirects=follow_redirects,
            timeout=USE_CLIENT_DEFAULT if timeout is None else timeout,
            extensions=extensions,
        ) as response:
            if not self.reads_body(response):
                return _with_body_prefix(response, b"")
            prefix: Final = (
                response.content[: self.max_bytes]
                if response.is_stream_consumed
                else await _async_decoded_prefix(response, self.max_bytes, self.max_wire_bytes, self.decode_layer)
            )
            return _with_body_prefix(response, prefix)


def _cached_pdf_verdict(url: str) -> bool | None:
    cached: Final = pdf_probe_verdicts.get_cache(url)
    return cached if isinstance(cached, bool) else None


def _remember_pdf_verdict(url: str, verdict: bool, ttl: int) -> bool:
    pdf_probe_verdicts.set_cache(url, verdict, ttl=ttl)
    return verdict


def _remember_probe_response(url: str, response: Response) -> bool:
    ttl: Final = _PDF_PROBE_VERDICT_TTL if response.status_code in _PDF_PROBE_STATUSES else _PDF_PROBE_FAILURE_TTL
    return _remember_pdf_verdict(url, _serves_pdf(response), ttl)


def _failed_pdf_probe(url: str, error: Exception) -> bool:
    verbose_logger.debug("PDF probe of %s failed, sending it as an image link: %s", url, error)
    return _remember_pdf_verdict(url, False, _PDF_PROBE_FAILURE_TTL)


def serves_pdf(url: str, timeout: float = NON_LLM_CONNECTION_TIMEOUT) -> bool:
    if MAX_IMAGE_URL_DOWNLOAD_SIZE_MB == 0:
        return False
    cached: Final = _cached_pdf_verdict(url)
    if cached is not None:
        return cached
    try:
        response: Final = safe_get(
            _BodyPrefixReader(litellm.module_level_client.client, deadline=time.monotonic() + timeout),
            url,
            headers=dict(_PDF_PROBE_HEADERS),
            timeout=timeout,
        )
    except _PDF_PROBE_FAILURES as e:
        return _failed_pdf_probe(url, e)
    return _remember_probe_response(url, response)


async def async_serves_pdf(url: str, timeout: float = NON_LLM_CONNECTION_TIMEOUT) -> bool:
    if MAX_IMAGE_URL_DOWNLOAD_SIZE_MB == 0:
        return False
    cached: Final = _cached_pdf_verdict(url)
    if cached is not None:
        return cached
    try:
        response: Final = await asyncio.wait_for(
            async_safe_get(
                _AsyncBodyPrefixReader(
                    litellm.module_level_aclient.client,
                    _PDF_SIGNATURE_WINDOW,
                    _wire_cap(int(MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * 1024 * 1024)),
                    _pdf_probe_reads_body,
                    _layer_prefix,
                ),
                url,
                headers=dict(_PDF_PROBE_HEADERS),
                timeout=timeout,
            ),
            timeout,
        )
    except _ASYNC_PDF_PROBE_FAILURES as e:
        return _failed_pdf_probe(url, e)
    return _remember_probe_response(url, response)


def _parse_remote_image(fields: Mapping[str, object]) -> _RemoteImage | None:
    if fields.get("type") != "image_url":
        return None
    image_url: Final = fields.get("image_url")
    image_url_fields: Final = _as_mapping(image_url)
    url: Final = _remote_url(image_url_fields.get("url") if image_url_fields is not None else image_url)
    return _RemoteImage(fields, image_url_fields, url) if url is not None else None


def _parse_remote_file(fields: Mapping[str, object]) -> _RemoteFile | None:
    file: Final = _as_mapping(fields.get("file")) if fields.get("type") == "file" else None
    url: Final = _remote_url(file.get("file_id")) if file is not None else None
    return _RemoteFile(fields, file, url) if file is not None and url is not None else None


def _parse_remote_source(fields: Mapping[str, object]) -> _RemoteSource | None:
    source: Final = _as_mapping(fields.get("source")) if fields.get("type") in _ANTHROPIC_MEDIA_BLOCK_TYPES else None
    url: Final = _remote_url(source.get("url")) if source is not None and source.get("type") == "url" else None
    return _RemoteSource(fields, source, url) if source is not None and url is not None else None


def _parse_remote_part(part: object) -> _RemoteImage | _RemoteFile | _RemoteSource | None:
    fields: Final = _as_mapping(part)
    if fields is None:
        return None
    return _parse_remote_image(fields) or _parse_remote_file(fields) or _parse_remote_source(fields)


def _remote_media(remote: _RemoteImage | _RemoteFile | _RemoteSource) -> RemoteMedia:
    match remote:
        case _RemoteImage(_, image_url, url):
            return RemoteMedia(url, image_url if image_url is not None else _NO_FIELDS, "image_url")
        case _RemoteFile(_, file, url):
            return RemoteMedia(url, file, "file")
        case _RemoteSource(part, source, url):
            return RemoteMedia(url, source, str(part.get("type")))


_PDF_FORMAT: Final = MappingProxyType({"format": "application/pdf"})


def _inferred_format(file: Mapping[str, object], url: str) -> Mapping[str, str]:
    return _PDF_FORMAT if "format" not in file and url.lower().endswith(".pdf") else MappingProxyType({})


def _inlined_image_url(image_url: Mapping[str, object] | None, data_url: str) -> Mapping[str, object] | str:
    return {**image_url, "url": data_url} if image_url is not None else data_url


def _inlined_file(file: Mapping[str, object], url: str, data_url: str) -> Mapping[str, object]:
    kept: Final = {k: v for k, v in file.items() if k != "file_id"}
    return {**kept, **_inferred_format(file, url), "file_data": data_url}


def _base64_source(url: str, data_url: str) -> Mapping[str, str]:
    fetched_media_type, data = data_url.removeprefix("data:").split(";base64,", 1)
    media_type: Final = "application/pdf" if url.lower().endswith(".pdf") else fetched_media_type
    return {"type": "base64", "media_type": media_type, "data": data}


def _inline(remote: _RemoteImage | _RemoteFile | _RemoteSource, data_url: str) -> Mapping[str, object]:
    match remote:
        case _RemoteImage(part, image_url, _):
            return {**part, "image_url": _inlined_image_url(image_url, data_url)}
        case _RemoteFile(part, file, url):
            return {**part, "file": _inlined_file(file, url, data_url)}
        case _RemoteSource(part, _, url):
            return {**part, "source": _base64_source(url, data_url)}


def _content_parts(message: Mapping[str, object]) -> tuple[object, ...]:
    content: Final = message.get("content")
    return tuple(content) if isinstance(content, list) else ()  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # parts are parsed one by one


def _inline_part(part: object, data_urls: Mapping[str, str], should_inline: Callable[[RemoteMedia], bool]) -> object:
    remote: Final = _parse_remote_part(part)
    if remote is None or not should_inline(_remote_media(remote)):
        return part
    data_url: Final = data_urls.get(remote.url)
    return _inline(remote, data_url) if data_url is not None else part


def _with_parts(message: AllMessageValues, rewrite: Callable[[object], object]) -> AllMessageValues:
    parts: Final = _content_parts(message)
    if not parts:
        return message
    rewritten: Final = {**message, "content": [rewrite(part) for part in parts]}
    return rewritten  # pyright: ignore[reportReturnType]  # the same message with some of its parts rewritten


def _inline_message(
    message: AllMessageValues, data_urls: Mapping[str, str], should_inline: Callable[[RemoteMedia], bool]
) -> AllMessageValues:
    return _with_parts(message, partial(_inline_part, data_urls=data_urls, should_inline=should_inline))


def _typed_link_part(part: object, link_type: Callable[[RemoteMedia], str | None]) -> object:
    remote: Final = _parse_remote_part(part)
    media_type: Final = link_type(_remote_media(remote)) if remote is not None else None
    match remote:
        case _RemoteImage(fields, image_url, url) if media_type is not None:
            image_url_fields: Final = image_url if image_url is not None else _NO_FIELDS
            return {**fields, "image_url": {**image_url_fields, "url": url, "format": media_type}}
        case _RemoteFile(fields, file, _) if media_type is not None:
            return {**fields, "file": {**file, "format": media_type}}
        case _:
            return part


def with_link_media_types(
    messages: Sequence[AllMessageValues], link_type: Callable[[RemoteMedia], str | None]
) -> list[AllMessageValues]:  # mutable-ok: every transform_request takes list[AllMessageValues]
    return [_with_parts(message, partial(_typed_link_part, link_type=link_type)) for message in messages]


def _pdf_formatted_part(part: object, pdf_links: frozenset[str], should_probe: Callable[[RemoteMedia], bool]) -> object:
    remote: Final = _parse_remote_part(part)
    match remote:
        case _RemoteImage(fields, image_url, url) if url in pdf_links and should_probe(_remote_media(remote)):
            image_url_fields: Final = image_url if image_url is not None else _NO_FIELDS
            return {**fields, "image_url": {**image_url_fields, "url": url, "format": "application/pdf"}}
        case _:
            return part


def _with_pdf_formats(
    messages: Iterable[AllMessageValues],
    probed: Iterable[tuple[str, bool]],
    should_probe: Callable[[RemoteMedia], bool],
) -> tuple[AllMessageValues, ...]:
    pdf_links: Final = frozenset(url for url, is_pdf in probed if is_pdf)
    if not pdf_links:
        return tuple(messages)
    rewrite: Final = partial(_pdf_formatted_part, pdf_links=pdf_links, should_probe=should_probe)
    return tuple(_with_parts(message, rewrite) for message in messages)


async def _fetch_data_url(url: str, in_flight: asyncio.Semaphore, timeout: float | httpx.Timeout | None) -> str:
    async with in_flight:
        return await async_convert_url_to_base64(url, timeout=timeout)


async def _serves_pdf_within(url: str, in_flight: asyncio.Semaphore) -> bool:
    async with in_flight:
        return await async_serves_pdf(url)


async def _gather_or_cancel_all(fetches: tuple["asyncio.Task[_Fetched]", ...]) -> tuple[_Fetched, ...]:
    try:
        return tuple(await asyncio.gather(*fetches))
    except BaseException:
        for fetch in fetches:
            fetch.cancel()
        await asyncio.gather(*fetches, return_exceptions=True)
        raise


async def async_convert_urls_to_base64(
    remote_urls: tuple[str, ...], timeout: float | httpx.Timeout | None = None
) -> tuple[str, ...]:
    in_flight: Final = asyncio.Semaphore(MAX_CONCURRENT_REMOTE_MEDIA_FETCHES)
    return await _gather_or_cancel_all(
        tuple(asyncio.create_task(_fetch_data_url(url, in_flight, timeout)) for url in remote_urls)
    )


async def _download_outcome(url: str, timeout: float | httpx.Timeout | None) -> "str | litellm.ImageFetchError":
    try:
        return await async_convert_url_to_base64(url, timeout=timeout)
    except litellm.ImageFetchError as error:
        return error


async def _downloads_through_first_failure(
    remote_urls: tuple[str, ...], timeout: float | httpx.Timeout | None
) -> "AsyncIterator[str | litellm.ImageFetchError]":
    for url in remote_urls:
        yield (outcome := await _download_outcome(url, timeout))
        if isinstance(outcome, litellm.ImageFetchError):
            return


async def async_fetch_urls_to_base64(
    remote_urls: tuple[str, ...], timeout: float | httpx.Timeout | None = None
) -> "Mapping[str, str | litellm.ImageFetchError]":
    outcomes: Final = tuple([outcome async for outcome in _downloads_through_first_failure(remote_urls, timeout)])
    return MappingProxyType(dict(zip(remote_urls[: len(outcomes)], outcomes, strict=True)))


def _remote_url_references(
    messages: Iterable[AllMessageValues], should_inline: Callable[[RemoteMedia], bool]
) -> tuple[str, ...]:
    parts: Final = chain.from_iterable(_content_parts(message) for message in messages)
    remotes: Final = (remote for part in parts if (remote := _parse_remote_part(part)) is not None)
    return tuple(remote.url for remote in remotes if should_inline(_remote_media(remote)))


def _remote_urls_to_inline(
    messages: Iterable[AllMessageValues], should_inline: Callable[[RemoteMedia], bool]
) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_remote_url_references(messages, should_inline)))


def _message_parts(messages: Iterable[AllMessageValues]) -> Iterator[object]:
    return chain.from_iterable(_content_parts(message) for message in messages)


def _file_of_file_part(part: object) -> Mapping[str, object] | None:
    fields: Final = _as_mapping(part)
    return _as_mapping(fields.get("file")) if fields is not None and fields.get("type") == "file" else None


def _file_id_url(part: object, url_starts: tuple[str, ...]) -> str | None:
    file: Final = _file_of_file_part(part)
    file_id: Final = file.get("file_id") if file is not None else None
    return file_id if isinstance(file_id, str) and file_id.startswith(url_starts) else None


def _is_readable_file_part_or_other_part(part: object) -> bool:
    fields: Final = _as_mapping(part)
    if fields is None or fields.get("type") != "file":
        return fields is not None
    file: Final = _file_of_file_part(part)
    file_id: Final = file.get("file_id") if file is not None else None
    return file is not None and (not file_id or isinstance(file_id, str))


def has_file_id_urls(messages: Iterable[AllMessageValues], url_starts: tuple[str, ...]) -> bool:
    return any(_file_id_url(part, url_starts) is not None for part in _message_parts(messages))


def file_id_urls_before_an_unreadable_part(
    messages: Iterable[AllMessageValues], url_starts: tuple[str, ...]
) -> tuple[str, ...]:
    readable_parts: Final = takewhile(_is_readable_file_part_or_other_part, _message_parts(messages))
    return tuple(dict.fromkeys(url for part in readable_parts if (url := _file_id_url(part, url_starts)) is not None))


def has_remote_media(messages: Iterable[AllMessageValues], matches: Callable[[RemoteMedia], bool]) -> bool:
    remotes: Final = (remote for part in _message_parts(messages) if (remote := _parse_remote_part(part)) is not None)
    return any(matches(_remote_media(remote)) for remote in remotes)


_DATA_URL_FIELDS: Final = frozenset(("url", "image_url", "video_url", "file", "file_data"))


def _is_base64_data_url(value: str) -> bool:
    return value.startswith("data:") and ";base64," in value


def _is_raw_base64_file_data(field: object, value: str) -> bool:
    return field in ("file", "file_data") and not value.startswith(("data:", "gs://", *_REMOTE_URL_PREFIXES))


def _field_bytes(field: object, value: object, depth: int) -> int:
    match value:
        case str() if field in _DATA_URL_FIELDS and _is_base64_data_url(value):
            return _data_url_bytes(value)
        case str() if _is_raw_base64_file_data(field, value):
            return _base64_bytes(value)
        case _:
            return content_bytes(value, depth)


def content_bytes(content: object, depth: int = 0) -> int:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return 0
    match content:
        case str():
            return len(content.encode())
        case {"type": "base64", "data": str(data)} | {"type": "input_audio", "input_audio": {"data": str(data)}}:
            return _base64_bytes(data)
        case Mapping():
            return sum(_field_bytes(field, value, depth + 1) for field, value in content.items())  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # values are measured one by one
        case list() | tuple():
            return sum(content_bytes(item, depth + 1) for item in content)  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # items are measured one by one
        case _:
            return 0


def _budget_left(available: int, copies: int, data_url: str) -> int:
    left: Final = available - copies * _data_url_bytes(data_url)
    if left < 0:
        raise litellm.ImageFetchError(f"Image download exceeds the remaining request budget of {available} bytes")
    return left


def _data_urls_within(
    references: tuple[str, ...], budget: int, timeout: float | httpx.Timeout | None
) -> tuple[str, ...]:
    finish_by: Final = _deadline_after(timeout)
    state: tuple[int, tuple[str, ...]] = (max(budget, 0), ())  # rebind-ok: sequential budget without recursion
    for url, copies in Counter(references).items():
        available, data_urls = state
        data_url = convert_url_to_base64(url, timeout, max_bytes=available // copies, finish_by=finish_by)
        state = (_budget_left(available, copies, data_url), (*data_urls, data_url))
    return state[1]


async def _async_data_urls_within(
    references: tuple[str, ...], budget: int, timeout: float | httpx.Timeout | None
) -> tuple[str, ...]:
    state: tuple[int, tuple[str, ...]] = (max(budget, 0), ())  # rebind-ok: sequential budget without recursion
    for url, copies in Counter(references).items():
        available, data_urls = state
        data_url = await async_convert_url_to_base64(url, timeout, max_bytes=available // copies)
        state = (_budget_left(available, copies, data_url), (*data_urls, data_url))
    return state[1]


def _image_url_or_file_data_link(part: object) -> object:
    fields: Final = _as_mapping(part)
    file: Final = _file_of_file_part(part)
    if file is not None:
        return file.get("file_data")
    if fields is None or fields.get("type") != "image_url":
        return None
    image_url: Final = fields.get("image_url")
    image_url_fields: Final = _as_mapping(image_url)
    return image_url_fields.get("url") if image_url_fields is not None else image_url


def links_image_url_or_file_data_starting_with(messages: Iterable[AllMessageValues], prefix: str) -> bool:
    links: Final = map(_image_url_or_file_data_link, _message_parts(messages))
    return any(isinstance(link, str) and link.startswith(prefix) for link in links)


def inline_remote_media(
    messages: list[AllMessageValues],  # mutable-ok: every transform_request takes list[AllMessageValues]
    should_inline: Callable[[RemoteMedia], bool] = inline_every_remote_url,
    max_total_bytes: int | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> list[AllMessageValues]:  # mutable-ok: every transform_request takes list[AllMessageValues]
    references: Final = _remote_url_references(messages, should_inline)
    remote_urls: Final = tuple(dict.fromkeys(references))
    if not remote_urls:
        return messages
    data_urls: Final = (
        tuple(convert_url_to_base64(url, timeout=timeout) for url in remote_urls)
        if max_total_bytes is None
        else _data_urls_within(references, max_total_bytes, timeout)
    )
    inlined: Final = MappingProxyType(dict(zip(remote_urls, data_urls, strict=True)))
    return [_inline_message(message, inlined, should_inline) for message in messages]


def _with_file_data_placeholder(part: object) -> object:
    fields: Final = _as_mapping(part)
    file: Final = _file_of_file_part(part)
    if fields is None or file is None or _remote_url(file.get("file_data")) is None:
        return part
    return {**fields, "file": {**file, "file_data": _REMOTE_MEDIA_PLACEHOLDER}}


def with_remote_media_placeholders(messages: Sequence[AllMessageValues]) -> tuple[AllMessageValues, ...]:
    placeholders: Final = MappingProxyType(
        dict.fromkeys(_remote_urls_to_inline(messages, inline_every_remote_url), _REMOTE_MEDIA_PLACEHOLDER)
    )
    inlined: Final = (_inline_message(message, placeholders, inline_every_remote_url) for message in messages)
    return tuple(_with_parts(message, _with_file_data_placeholder) for message in inlined)


async def async_inline_remote_media(
    messages: list[AllMessageValues],  # mutable-ok: every transform_request takes list[AllMessageValues]
    should_inline: Callable[[RemoteMedia], bool] = inline_every_remote_url,
    max_total_bytes: int | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> list[AllMessageValues]:  # mutable-ok: every transform_request takes list[AllMessageValues]
    references: Final = _remote_url_references(messages, should_inline)
    remote_urls: Final = tuple(dict.fromkeys(references))
    if not remote_urls:
        return messages
    data_urls: Final = (
        await async_convert_urls_to_base64(remote_urls, timeout)
        if max_total_bytes is None
        else await _async_data_urls_within(references, max_total_bytes, timeout)
    )
    inlined: Final = MappingProxyType(dict(zip(remote_urls, data_urls, strict=True)))
    return [_inline_message(message, inlined, should_inline) for message in messages]


def format_pdf_links(
    messages: Sequence[AllMessageValues], should_probe: Callable[[RemoteMedia], bool]
) -> tuple[AllMessageValues, ...]:
    links: Final = _remote_urls_to_inline(messages, should_probe)
    if not links:
        return tuple(messages)
    with ThreadPoolExecutor(max_workers=min(MAX_CONCURRENT_REMOTE_MEDIA_FETCHES, len(links))) as probes:
        verdicts: Final = tuple(probes.map(serves_pdf, links))
    return _with_pdf_formats(messages, zip(links, verdicts, strict=True), should_probe)


async def async_format_pdf_links(
    messages: Sequence[AllMessageValues], should_probe: Callable[[RemoteMedia], bool]
) -> tuple[AllMessageValues, ...]:
    links: Final = _remote_urls_to_inline(messages, should_probe)
    if not links:
        return tuple(messages)
    in_flight: Final = asyncio.Semaphore(MAX_CONCURRENT_REMOTE_MEDIA_FETCHES)
    verdicts: Final = await _gather_or_cancel_all(
        tuple(asyncio.create_task(_serves_pdf_within(url, in_flight)) for url in links)
    )
    return _with_pdf_formats(messages, zip(links, verdicts, strict=True), should_probe)
