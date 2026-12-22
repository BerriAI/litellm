"""Turn an ordered upload into one self-contained artifact. Names are relative to the HTML page."""

from base64 import b64encode
from collections.abc import Mapping, Sequence
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
from io import StringIO
from pathlib import PurePosixPath
from typing import Final
from urllib.parse import unquote

from pydantic import ConfigDict, Field, model_validator

from litellm.proxy.artifacts.service import MAX_ARTIFACT_BYTES, Refused
from litellm.proxy.common_utils.static_asset_utils import detect_local_image_media_type
from litellm.types.llms.base_model import LiteLLMBaseModel

MAX_FILES: Final = 32
_IMAGE_TYPES: Final = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
TOO_LARGE: Final = Refused("The page with embedded images must fit in 3 MiB.")


class FileSpec(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=256, pattern=r"^[^/\\?#:\x00-\x1f]+(/[^/\\?#:\x00-\x1f]+)*$")
    size: int = Field(strict=True, gt=0, le=MAX_ARTIFACT_BYTES)
    sha256: str = Field(pattern="^[a-f0-9]{64}$")

    @property
    def extension(self) -> str:
        return PurePosixPath(self.name).suffix.lower()

    @model_validator(mode="after")
    def valid_path(self) -> "FileSpec":
        if any(part.startswith(".") or part.strip() != part for part in self.name.split("/")):
            raise ValueError("Use relative names without hidden files or directory traversal")
        if self.extension not in (*_IMAGE_TYPES, ".html", ".htm", ".md"):
            raise ValueError("Use HTML, Markdown, PNG, JPEG, or WebP")
        return self


class Manifest(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    files: tuple[FileSpec, ...] = Field(min_length=1, max_length=MAX_FILES)
    title: str | None = Field(default=None, min_length=1, max_length=200, pattern=r"^[^\x00]+$")
    artifact_id: str | None = None

    @model_validator(mode="after")
    def valid_bundle(self) -> "Manifest":
        if len({file.name for file in self.files}) != len(self.files):
            raise ValueError("Use distinct file names")
        if len(self.files) > 1 and (
            self.files[0].extension not in (".html", ".htm")
            or any(file.extension not in _IMAGE_TYPES for file in self.files[1:])
        ):
            raise ValueError("Send one HTML file first, followed by its images")
        if sum(file.size for file in self.files) > MAX_ARTIFACT_BYTES:
            raise ValueError(TOO_LARGE.reason)
        return self

    @property
    def page_title(self) -> str:
        return self.title or self.files[0].name.rsplit("/", 1)[-1][:200]


class _ImageSources(HTMLParser):
    """Splice only matched img tags so scripts, entities and the original document survive unchanged."""

    def __init__(self, page: str, images: Mapping[str, str]) -> None:
        super().__init__()
        self.page = page
        self.images = images
        self.used = frozenset[str]()
        self.parts = StringIO()
        self.cursor = 0
        self.line = 1
        self.start = 0
        self.size = len(page.encode())
        self.error: Refused | None = None

    def handle_starttag(self, tag: str, attrs: Sequence[tuple[str, str | None]]) -> None:
        if tag != "img" or self.error:
            return
        src: Final = (dict(attrs).get("src") or "").strip()
        if not src or src.lower().startswith(("data:", "blob:", "https:", "http:", "//", "#")):
            return
        name: Final = unquote(src.split("?", 1)[0].split("#", 1)[0]).removeprefix("./")
        uri: Final = self.images.get(name)
        if uri is None:
            self.error = Refused("A local img src is missing from the upload. Include all referenced images.")
            return
        line, column = self.getpos()
        while self.line < line:
            self.start = self.page.index("\n", self.start) + 1
            self.line += 1
        pos: Final = self.start + column
        other: Final = "".join(f' {key}="{escape(value or "")}"' for key, value in attrs if key != "src")
        replacement: Final = f'<img src="{uri}"{other}>'
        original: Final = self.get_starttag_text() or ""
        self.size += len(replacement.encode()) - len(original.encode())
        if self.size > MAX_ARTIFACT_BYTES:
            self.error = TOO_LARGE
            return
        self.used |= {name}
        self.parts.write(self.page[self.cursor : pos])
        self.parts.write(replacement)
        self.cursor = pos + len(original)

    def embed(self) -> str | Refused:
        self.feed(self.page)
        self.close()
        if self.error:
            return self.error
        if frozenset(self.images) != self.used:
            return Refused("Only upload images referenced by an img src in this page.")
        self.parts.write(self.page[self.cursor :])
        return self.parts.getvalue()


def pack(manifest: Manifest, contents: Sequence[bytes]) -> str | Refused:
    if len(manifest.files) != len(contents):
        return Refused("Send every declared file exactly once, in order.")
    pairs: Final = tuple(zip(manifest.files, contents, strict=True))
    for file, data in pairs:
        if len(data) != file.size or sha256(data).hexdigest() != file.sha256:
            return Refused("File size or SHA-256 mismatch. Check the files and their order.")
        if file.extension in _IMAGE_TYPES and detect_local_image_media_type(data) != _IMAGE_TYPES[file.extension]:
            return Refused("An image does not match its extension.")
    images: Final = {
        file.name: f"data:{_IMAGE_TYPES[file.extension]};base64,{b64encode(data).decode('ascii')}"
        for file, data in pairs
        if file.extension in _IMAGE_TYPES
    }
    first: Final = manifest.files[0]
    if first.extension in _IMAGE_TYPES:
        result: Final = f'<!doctype html><img style="max-width:100%" src="{images[first.name]}" alt="{escape(manifest.page_title)}">'
        return result if len(result.encode()) <= MAX_ARTIFACT_BYTES else TOO_LARGE
    try:
        page: Final = contents[0].decode()
        if not page.strip() or "\x00" in page:
            return Refused("Send a non-empty document without NUL characters.")
        return page if first.extension == ".md" else _ImageSources(page, images).embed()
    except (ValueError, AssertionError):
        return Refused("Could not parse the uploaded document as UTF-8.")
