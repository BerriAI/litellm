import hashlib
import os
import re
import shutil
import stat as statlib
from bisect import bisect_right
from codecs import getincrementaldecoder
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path as SyncPath
from secrets import token_hex
from typing import IO, Final
from urllib.parse import quote

from anyio import AsyncFile, Path, open_file, to_thread
from cachetools import LRUCache
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import (
    FileResponse,
    MalformedRangeHeader,
    PlainTextResponse,
    RangeNotSatisfiable,
    Response,
    StreamingResponse,
)
from starlette.routing import Match, Mount
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Receive, Scope, Send

from litellm._logging import verbose_proxy_logger
from litellm.proxy.middleware.security_headers_middleware import SecurityHeadersMiddleware
from litellm.proxy.middleware.ui_asset_delivery import UIAssetDeliveryMiddleware
from litellm.types.proxy.discovery_endpoints.ui_discovery_endpoints import LITELLM_UI_CONFIG_PATH, UI_CONFIG_PATH

_PACKAGED_UI_PATH: Final = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_experimental", "out")
_ASSET_PREFIX: Final = "/litellm-asset-prefix"
_CONTROL_PLANE_UI_MARKER: Final = "litellm-control-plane-ui.txt"
_REWRITABLE_ASSETS: Final = (".html", ".js", ".mjs", ".css", ".json", ".map", ".txt", ".svg", ".webmanifest")
_PROXY_BINARY_ASSETS: Final = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf", ".eot")
_MAX_REWRITTEN_BYTES: Final = 32 * 1024 * 1024
_MAX_PROXY_REWRITTEN_BYTES: Final = 128 * 1024 * 1024
_REWRITE_CHUNK_BYTES: Final = 256 * 1024
_INDEX_ASSET_ROOT: Final = re.compile(r"""\b(?:src|href)=["'](/[^"'?#\s]*?)/_next/""")


def _has_content(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    try:
        with os.scandir(path) as entries:
            return any(entries)
    except OSError:
        return False


def _valid_ui_directory(path: str) -> bool:
    return os.path.exists(os.path.join(path, "index.html")) and os.path.isdir(os.path.join(path, "_next"))


def _is_pre_restructured(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    if os.path.exists(os.path.join(path, ".litellm_ui_ready")):
        return True
    if not os.path.exists(os.path.join(path, "index.html")):
        return False
    try:
        with os.scandir(path) as entries:
            return any(
                entry.is_dir()
                and not entry.name.startswith("_")
                and os.path.exists(os.path.join(entry.path, "index.html"))
                for entry in entries
            )
    except OSError:
        return False


def _select_ui_path(*, require_control_plane_marker: bool = False) -> str:
    non_root: Final = os.getenv("LITELLM_NON_ROOT", "").lower() == "true"
    default_path: Final = "/var/lib/litellm/ui" if non_root else _PACKAGED_UI_PATH
    runtime_path: Final = os.getenv("LITELLM_UI_PATH", default_path)
    if runtime_path == _PACKAGED_UI_PATH:
        return _PACKAGED_UI_PATH
    if _has_content(runtime_path):
        return runtime_path
    if require_control_plane_marker and not _is_control_plane_export(_PACKAGED_UI_PATH):
        return _PACKAGED_UI_PATH
    try:
        os.makedirs(runtime_path, exist_ok=True)
        if not _has_content(runtime_path) and _has_content(_PACKAGED_UI_PATH):
            shutil.copytree(_PACKAGED_UI_PATH, runtime_path, dirs_exist_ok=True)
            return runtime_path
    except (OSError, shutil.Error) as exc:
        verbose_proxy_logger.warning("Failed to populate UI at %s: %s", runtime_path, exc)
    verbose_proxy_logger.warning("Falling back to packaged UI at %s", _PACKAGED_UI_PATH)
    return _PACKAGED_UI_PATH


def _is_control_plane_export(path: str) -> bool:
    return os.path.isfile(os.path.join(path, _CONTROL_PLANE_UI_MARKER)) and _valid_ui_directory(path)


def _with_server_root(content: str, root_path: str) -> str:
    return content.replace(_ASSET_PREFIX, root_path).replace(LITELLM_UI_CONFIG_PATH, f"{root_path}{UI_CONFIG_PATH}")


def _legacy_ui_root(path: str) -> str:
    try:
        html: Final = (SyncPath(path) / "index.html").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    roots: Final = {match[1] for match in _INDEX_ASSET_ROOT.finditer(html)}
    if len(roots) != 1 or _ASSET_PREFIX in roots:
        return ""
    root: Final = next(iter(roots))
    return "" if root.startswith("//") else root


def get_ui_root_path(scope: Mapping[str, object]) -> str:
    root_path: Final = scope.get("root_path")
    return root_path if isinstance(root_path, str) else ""


class _UIFiles(StaticFiles):
    def __init__(self, directory: str, *, html: bool, flat_routes: bool = False) -> None:
        super().__init__(directory=directory, html=html)
        self.flat_routes: Final = flat_routes

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        resolved, info = super().lookup_path(path)
        if info is not None or not self.flat_routes:
            return resolved, info
        directory, filename = os.path.split(path)
        flat: Final = directory if filename == "index.html" else path
        if not flat or flat.split(os.sep, 1)[0] in {"_next", "litellm-asset-prefix"}:
            return resolved, info
        asset, asset_info = super().lookup_path(f"{flat}.html")
        if asset_info is None:
            return resolved, info
        return (asset, asset_info) if filename == "index.html" else super().lookup_path(".")


def _without_validators(scope: Scope) -> Scope:
    conditional_headers: Final = (b"if-none-match", b"if-modified-since")
    return {
        **scope,
        "headers": [(key, value) for key, value in Headers(scope=scope).raw if key not in conditional_headers],
    }


_RepresentationKey = tuple[str, int, int, int, int, str]


def _representation_key(path: str, stat: os.stat_result, root: str) -> _RepresentationKey:
    return (path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, root)


def _replace_chunk(chunk: bytes, old: bytes, new: bytes, *, final: bool) -> tuple[bytes, bytes]:
    if not final:
        for size in range(min(len(old) - 1, len(chunk)), 0, -1):
            if chunk.endswith(old[:size]):
                last_match = chunk.rfind(old)
                if last_match < 0 or len(chunk) - size >= last_match + len(old):
                    return chunk[:-size].replace(old, new), chunk[-size:]
                break
    return chunk.replace(old, new), b""


class _ProxyRewrite:
    def __init__(self, root: str, pending: tuple[bytes, ...] = (b"", b"", b"")) -> None:
        root_bytes: Final = root.encode()
        self.rules: Final = (
            (b"\r\n", b"\n"),
            (_ASSET_PREFIX.encode(), root_bytes),
            (LITELLM_UI_CONFIG_PATH.encode(), root_bytes + UI_CONFIG_PATH.encode()),
        )
        self.pending = pending

    def apply(self, chunk: bytes, *, final: bool) -> bytes:
        pending: Final[list[bytes]] = []  # mutable-ok: accumulate bounded rewrite carry for each rule
        output = chunk  # rebind-ok: each rewrite consumes the previous rule's output
        for index, (old, new) in enumerate(self.rules):
            replaced, remainder = _replace_chunk(self.pending[index] + output, old, new, final=final)
            pending.append(remainder)
            output = replaced.replace(b"\r", b"\n") if index == 0 else replaced
        self.pending = tuple(pending)
        return output


@dataclass(frozen=True, slots=True)
class _RewriteIndex:
    root: str
    size: int
    offsets: tuple[int, ...]
    pending: tuple[tuple[bytes, ...], ...]

    async def read(self, source: AsyncFile[bytes], start: int, end: int) -> AsyncIterator[bytes]:
        block: Final = bisect_right(self.offsets, start) - 1
        rewrite: Final = _ProxyRewrite(self.root, self.pending[block])
        position = self.offsets[block]  # rebind-ok: track the rewritten stream offset
        await source.seek(block * _REWRITE_CHUNK_BYTES)
        while position < end:
            raw = await source.read(_REWRITE_CHUNK_BYTES)
            chunk = rewrite.apply(raw, final=not raw)
            next_position = position + len(chunk)
            if next_position > start:
                yield chunk[max(0, start - position) : end - position]
            if not raw:
                break
            position = next_position


_Representation = tuple[bytes | _RewriteIndex, str]


@dataclass(frozen=True, slots=True)
class _RewriteStream:
    index: _RewriteIndex
    source: AsyncFile[bytes]

    @property
    def size(self) -> int:
        return self.index.size

    def read(self, start: int, end: int) -> AsyncIterator[bytes]:
        return self.index.read(self.source, start, end)


def _representation_cost(asset: _Representation | None) -> int:
    if asset is None:
        return 1024
    data = asset[0]
    return 1024 + (len(data) if isinstance(data, bytes) else len(data.offsets) * 256)


class _RepresentationCache(LRUCache[_RepresentationKey, _Representation | None]):
    def __init__(self, max_bytes: int = _MAX_REWRITTEN_BYTES) -> None:
        super().__init__(maxsize=max_bytes, getsizeof=_representation_cost)

    def remember(self, key: _RepresentationKey, body: bytes) -> tuple[bytes, str]:
        asset: Final = (body, f'"{hashlib.sha256(body).hexdigest()}"')
        if len(body) + 1024 <= self.maxsize:
            self[key] = asset
        return asset


def _index_rewritten_proxy_asset(source: IO[bytes], root: str) -> _Representation | None:
    rewrite: Final = _ProxyRewrite(root)
    decoder: Final = getincrementaldecoder("utf-8")()
    original: Final = hashlib.sha256()
    rewritten: Final = hashlib.sha256()
    offsets: Final[list[int]] = []  # mutable-ok: append checkpoints in one pass
    pending: Final[list[tuple[bytes, ...]]] = []  # mutable-ok: append carry state in one pass
    size = 0  # rebind-ok: accumulate the rewritten length as chunks arrive
    while True:
        raw = source.read(_REWRITE_CHUNK_BYTES)
        try:
            decoder.decode(raw, final=not raw)
        except UnicodeDecodeError:
            return None
        offsets.append(size)
        pending.append(rewrite.pending)
        chunk = rewrite.apply(raw, final=not raw)
        original.update(raw)
        rewritten.update(chunk)
        size += len(chunk)
        if not raw:
            break
    if original.digest() == rewritten.digest():
        return None
    return _RewriteIndex(root, size, tuple(offsets), tuple(pending)), f'"{rewritten.hexdigest()}"'


def _preindex_large_assets(directory: str, root: str, cache: _RepresentationCache) -> None:
    for folder, _, filenames in os.walk(os.path.realpath(directory)):
        for name in filenames:
            if not name.endswith(_PROXY_BINARY_ASSETS):
                _preindex_large_asset(os.path.join(folder, name), root, cache)


def _preindex_large_asset(path: str, root: str, cache: _RepresentationCache) -> None:
    try:
        info: Final = os.lstat(path)
        if not statlib.S_ISREG(info.st_mode) or info.st_size + 1024 <= cache.maxsize:
            return
        with open(path, "rb") as source:
            key: Final = _representation_key(path, os.fstat(source.fileno()), root)
            indexed: Final = _index_rewritten_proxy_asset(source, root)
            if _representation_cost(indexed) <= cache.maxsize:
                cache[key] = indexed  # rebind-ok: populate the shared cache before mounting
    except OSError:
        verbose_proxy_logger.warning("Unable to preindex Admin UI asset at %s", path)


class _MountedUIFiles(_UIFiles):
    def __init__(
        self,
        mount_path: str,
        directory: str,
        *,
        html: bool = False,
        flat_routes: bool = False,
        legacy_root: str = "",
        native_not_found_prefix: str | None = None,
        read_bytes: Callable[[Path], Awaitable[bytes]] = Path.read_bytes,
    ) -> None:
        super().__init__(directory=directory, html=html, flat_routes=flat_routes)
        self.mount_path: Final = mount_path
        self.rewritten_assets: Final = _RepresentationCache()
        self.read_bytes: Final = read_bytes
        self.native_not_found_prefix: Final = native_not_found_prefix
        self.legacy_urls: Final = (
            re.compile(rf"(?<![\w./%-]){re.escape(legacy_root)}(?=/_next/|{re.escape(UI_CONFIG_PATH)})")
            if legacy_root
            else None
        )

    async def get_response(self, path: str, scope: Scope) -> Response:
        root: Final = get_ui_root_path(scope).removesuffix(self.mount_path).rstrip("/")
        rewrite: Final = (root.startswith("/") and not root.startswith("//")) or self.legacy_urls is not None
        response: Final = await super().get_response(path, _without_validators(scope) if rewrite else scope)
        if response.status_code == 404 and self.native_not_found_prefix is not None:
            route: Final = get_route_path(scope).rstrip("/")
            if route == self.native_not_found_prefix or route.startswith(f"{self.native_not_found_prefix}/"):
                raise HTTPException(status_code=404)
        if not rewrite:
            return _preserve_file_status(response)
        headers: Final = Headers(scope=scope)
        if not isinstance(response, FileResponse) or response.stat_result is None:
            return response
        if not str(response.path).endswith(_REWRITABLE_ASSETS):
            if response.status_code == 200 and self.is_not_modified(response.headers, headers):
                return NotModifiedResponse(response.headers)
            return _preserve_file_status(response)
        body, etag = await self._representation(os.fspath(response.path), response.stat_result, quote(root))
        mounted_headers: Final = Headers({**response.headers, "etag": etag, "content-length": str(len(body))})
        if response.status_code == 200 and self.is_not_modified(mounted_headers, _etag_validator(headers)):
            return NotModifiedResponse(mounted_headers)
        if response.status_code != 200:
            return Response(
                b"" if scope.get("method") == "HEAD" else body,
                status_code=response.status_code,
                headers=mounted_headers,
            )
        return _slice_rewritten_asset(response, body, mounted_headers, scope)

    async def _representation(self, path: str, stat: os.stat_result, root: str) -> tuple[bytes, str]:
        key: Final = _representation_key(path, stat, root)
        cached: Final = self.rewritten_assets.get(key)
        if cached is not None and isinstance(cached[0], bytes):
            return cached[0], cached[1]
        body: Final = _rewrite_mounted_asset(await self.read_bytes(Path(path)), root, self.legacy_urls)
        return self.rewritten_assets.remember(key, body)


class _ControlPlaneUiMount(Mount):
    def __init__(self, path: str, files: _MountedUIFiles, name: str, api_matches: Callable[[Scope], bool]) -> None:
        super().__init__(
            path, SecurityHeadersMiddleware(UIAssetDeliveryMiddleware(files, immutable=name != "ui")), name=name
        )
        self.api_matches: Final = api_matches

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope.get("type") == "http" and scope.get("method") not in {"GET", "HEAD"}:
            return Match.NONE, {}
        match, child_scope = super().matches(scope)
        if match is Match.FULL and self.api_matches(scope):
            return Match.NONE, {}
        return match, child_scope


class _NonSuccessFileResponse(FileResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers: Final = [(key, value) for key, value in Headers(scope=scope).raw if key != b"range"]
        await super().__call__({**scope, "headers": headers}, receive, send)


def _preserve_file_status(response: Response) -> Response:
    if not isinstance(response, FileResponse) or response.status_code == 200:
        return response
    return _NonSuccessFileResponse(
        response.path, status_code=response.status_code, headers=response.headers, stat_result=response.stat_result
    )


def _etag_validator(headers: Headers) -> Headers:
    return Headers({"if-none-match": headers.get("if-none-match", "")})


def _asset_response(
    body: bytes | _RewriteStream, start: int, end: int, status: int, headers: Mapping[str, str], *, head: bool
) -> Response:
    if isinstance(body, _RewriteStream) and not head:
        return StreamingResponse(body.read(start, end), status_code=status, headers=headers)
    return Response(
        b"" if isinstance(body, _RewriteStream) or head else body[start:end], status_code=status, headers=headers
    )


async def _multipart_asset(
    asset: _RewriteStream, ranges: Sequence[tuple[int, int]], part_header: Callable[[int, int], bytes], boundary: str
) -> AsyncIterator[bytes]:
    for start, end in ranges:
        yield part_header(start, end)
        async for chunk in asset.read(start, end):
            yield chunk
        yield b"\r\n"
    yield f"--{boundary}--".encode()


def _slice_rewritten_asset(
    response: FileResponse, body: bytes | _RewriteStream, headers: Headers, scope: Scope
) -> Response:
    request_headers: Final = Headers(scope=scope)
    http_range: Final = request_headers.get("range")
    if_range: Final = request_headers.get("if-range")
    method: Final[object] = scope.get("method")
    head: Final = method == "HEAD"
    size: Final = len(body) if isinstance(body, bytes) else body.size
    if http_range is None or if_range not in (None, headers["etag"]):
        return _asset_response(body, 0, size, response.status_code, headers, head=head)
    try:
        ranges: Final = response._parse_range_header(http_range, size)  # pyright: ignore[reportPrivateUsage]  # Match Starlette's file range parsing.
    except MalformedRangeHeader as exc:
        return PlainTextResponse(exc.content, status_code=400)
    except RangeNotSatisfiable:
        return PlainTextResponse(status_code=416, headers={"content-range": f"bytes */{size}"})

    if len(ranges) == 1:
        start, end = ranges[0]
        return _asset_response(
            body,
            start,
            end,
            206,
            {**headers, "content-range": f"bytes {start}-{end - 1}/{size}", "content-length": str(end - start)},
            head=head,
        )

    boundary: Final = token_hex(13)
    length, part_header = response.generate_multipart(ranges, boundary, size, headers["content-type"])
    multipart_headers: Final = {
        **headers,
        "content-type": f"multipart/byteranges; boundary={boundary}",
        "content-length": str(length),
    }
    if head:
        return Response(b"", status_code=206, headers=multipart_headers)
    if isinstance(body, _RewriteStream):
        return StreamingResponse(
            _multipart_asset(body, ranges, part_header, boundary), status_code=206, headers=multipart_headers
        )
    parts: Final = b"".join(part_header(start, end) + body[start:end] + b"\r\n" for start, end in ranges)
    return Response(parts + f"--{boundary}--".encode(), status_code=206, headers=multipart_headers)


def _rewrite_mounted_asset(body: bytes, root_path: str, legacy_urls: re.Pattern[str] | None) -> bytes:
    try:
        content: Final = body.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return body
    rebased: Final = (
        legacy_urls.sub(
            lambda match: root_path or (_ASSET_PREFIX if content.startswith("/_next/", match.end()) else "/litellm"),
            content,
        )
        if legacy_urls is not None
        else content
    )
    rewritten: Final = _with_server_root(rebased, root_path) if root_path else rebased
    return rewritten.encode("utf-8") if rewritten != content else body


def restructure_ui_html_files(path: str) -> None:
    for root, _, files in os.walk(path):
        first_segment = os.path.relpath(root, path).split(os.sep, 1)[0]
        if first_segment in {"_next", "litellm-asset-prefix"}:
            continue
        for filename in files:
            if not filename.endswith(".html") or filename == "index.html":
                continue
            file_path = os.path.join(root, filename)
            target_dir = os.path.splitext(file_path)[0]
            os.makedirs(target_dir, exist_ok=True)
            try:
                os.replace(file_path, os.path.join(target_dir, "index.html"))
            except FileNotFoundError:
                continue


class _ProxyUIFiles(_UIFiles):
    def __init__(
        self, directory: str, *, html: bool, flat_routes: bool, root: str, rewritten_assets: _RepresentationCache
    ) -> None:
        super().__init__(directory=directory, html=html, flat_routes=flat_routes)
        self.root: Final = root
        self.rewritten_assets: Final = rewritten_assets

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        is_flat_html: Final = path.endswith(".html") and os.path.basename(path) != "index.html"
        is_static_path: Final = path.split(os.sep, 1)[0] in {"_next", "litellm-asset-prefix"}
        if self.flat_routes and is_flat_html and not is_static_path:
            return "", None
        return super().lookup_path(path)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        assert scope["type"] == "http"
        if not self.config_checked:
            await self.check_config()
            self.config_checked = True
        response: Final = await super().get_response(self.get_path(scope), _without_validators(scope))
        if not isinstance(response, FileResponse) or response.stat_result is None:
            return await response(scope, receive, send)
        if self.flat_routes and response.status_code == 404:
            raise HTTPException(status_code=404)
        path: Final = os.fspath(response.path)
        if path.endswith(_PROXY_BINARY_ASSETS):
            return await self._native_response(response, scope)(scope, receive, send)
        try:
            source: Final = await open_file(path, "rb")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404) from exc
        async with source:
            info: Final = os.fstat(source.wrapped.fileno())
            asset: Final = await self._representation(path, info, source)
            if info != response.stat_result:
                response.stat_result = info
                for name in ("content-length", "last-modified", "etag"):
                    del response.headers[name]
                response.set_stat_headers(info)
            rewritten: Final = (
                self._native_response(response, scope)
                if asset is None
                else self._rewritten_response(response, asset, source, scope)
            )
            await rewritten(scope, receive, send)

    def _native_response(self, response: FileResponse, scope: Scope) -> Response:
        if response.status_code == 200 and self.is_not_modified(response.headers, Headers(scope=scope)):
            return NotModifiedResponse(response.headers)
        return response

    def _rewritten_response(
        self, response: FileResponse, asset: _Representation, source: AsyncFile[bytes], scope: Scope
    ) -> Response:
        request_headers: Final = Headers(scope=scope)
        data, etag = asset
        body: Final = data if isinstance(data, bytes) else _RewriteStream(data, source)
        size: Final = len(body) if isinstance(body, bytes) else body.size
        headers: Final = Headers({**response.headers, "etag": etag, "content-length": str(size)})
        if response.status_code == 200 and self.is_not_modified(headers, _etag_validator(request_headers)):
            return NotModifiedResponse(headers)
        return _slice_rewritten_asset(response, body, headers, scope)

    async def _representation(
        self, path: str, stat: os.stat_result, source: AsyncFile[bytes]
    ) -> _Representation | None:
        key: Final = _representation_key(path, stat, self.root)
        try:
            return self.rewritten_assets[key]
        except KeyError:
            return await self._build_representation(key, source, stat.st_size)

    async def _build_representation(
        self, key: _RepresentationKey, source: AsyncFile[bytes], size: int
    ) -> _Representation | None:
        if size + 1024 <= self.rewritten_assets.maxsize:
            body: Final = await source.read()
            rewritten: Final = _rewrite_proxy_asset(body, self.root)
            if rewritten == body:
                self.rewritten_assets[key] = None
                return None
            if len(rewritten) + 1024 <= self.rewritten_assets.maxsize:
                return self.rewritten_assets.remember(key, rewritten)
            await source.seek(0)
        indexed: Final = await to_thread.run_sync(_index_rewritten_proxy_asset, source.wrapped, self.root)
        if _representation_cost(indexed) <= self.rewritten_assets.maxsize:
            self.rewritten_assets[key] = indexed
        return indexed


def _rewrite_proxy_asset(body: bytes, root: str) -> bytes:
    if b"/litellm" not in body and b"\r" not in body:
        return body
    try:
        content: Final = body.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return body
    return _with_server_root(content, root).encode("utf-8")


def mount_admin_ui(app: FastAPI) -> str:
    path: Final = _select_ui_path()
    root: Final = app.root_path if app.root_path != "/" else ""
    _mount_ui_at_path(app, path, proxy_root=root)
    return path


def mount_control_plane_ui(
    app: FastAPI, api_matches: Callable[[Scope], bool], *, disabled: bool, api_prefix: str
) -> bool:
    path: Final = _select_ui_path(require_control_plane_marker=True)
    if not _is_control_plane_export(path):
        return False
    return disabled or _mount_ui_at_path(app, path, api_matches=api_matches, api_prefix=api_prefix)


def _mount_ui_at_path(
    app: FastAPI,
    path: str,
    *,
    api_matches: Callable[[Scope], bool] | None = None,
    proxy_root: str = "",
    api_prefix: str = "",
) -> bool:
    try:
        if path != _PACKAGED_UI_PATH and not _valid_ui_directory(_PACKAGED_UI_PATH):
            verbose_proxy_logger.error("Packaged UI at %s is invalid or incomplete.", _PACKAGED_UI_PATH)
        if not _valid_ui_directory(path):
            verbose_proxy_logger.error("Selected UI path %s is invalid or incomplete.", path)
        assets: Final = os.path.join(path, "_next")
        legacy_root: Final = _legacy_ui_root(path) if api_matches is not None else ""
        restructured: Final = _is_pre_restructured(path)
        shared: Final = os.path.isfile(os.path.join(path, _CONTROL_PLANE_UI_MARKER))
        writable: Final = os.access(path, os.W_OK)
        rewrite_proxy: Final = bool(proxy_root) and writable
        flat_routes: Final = not restructured and (rewrite_proxy or (shared and (writable or api_matches is not None)))
        proxy_cache: Final = _RepresentationCache(_MAX_PROXY_REWRITTEN_BYTES) if rewrite_proxy else None
        if proxy_cache is not None:
            _preindex_large_assets(path, proxy_root, proxy_cache)
        for mount, directory, name in (
            ("/_next", assets, "next_static"),
            (f"{_ASSET_PREFIX}/_next", assets, "next_static"),
            ("/ui", path, "ui"),
        ):
            html = name == "ui"
            if api_matches is not None:
                files = _MountedUIFiles(
                    mount,
                    directory,
                    html=html,
                    flat_routes=html and flat_routes,
                    legacy_root=legacy_root,
                    native_not_found_prefix=(
                        api_prefix.removeprefix(mount)
                        if html and (api_prefix == mount or api_prefix.startswith(f"{mount}/"))
                        else None
                    ),
                )
                app.router.routes.append(_ControlPlaneUiMount(mount, files, name, api_matches))
            elif proxy_cache is not None:
                app.mount(
                    mount,
                    UIAssetDeliveryMiddleware(
                        _ProxyUIFiles(
                            directory,
                            html=html,
                            flat_routes=html and flat_routes,
                            root=proxy_root,
                            rewritten_assets=proxy_cache,
                        ),
                        immutable=not html,
                    ),
                    name=name,
                )
            else:
                app.mount(
                    mount,
                    UIAssetDeliveryMiddleware(
                        _UIFiles(directory, html=html, flat_routes=html and flat_routes), immutable=not html
                    ),
                    name=name,
                )
        if not restructured and not flat_routes:
            if writable:
                restructure_ui_html_files(path)
            else:
                verbose_proxy_logger.warning("Cannot restructure UI at %s: path is not writable.", path)
    except Exception:
        verbose_proxy_logger.exception("Unable to prepare the Admin UI static export")
        return False
    return True
