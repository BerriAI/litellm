from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from urllib.parse import quote

from mcp_native_read import ToolRequest
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from mcp.types import CallToolResult


class GitHub(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    owner: str = Field(pattern=r"^[a-z0-9-]+$", repr=False)
    repo: str = Field(pattern=r"^[a-zA-Z0-9_.-]+$", repr=False)
    path: str = Field(repr=False)
    commit: str = Field(pattern=r"^[0-9a-f]{40}$", repr=False)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)

    @field_validator("path", "repo")
    @classmethod
    def relative_path(cls, value: str) -> str:
        if any(part in ("", ".", "..") for part in value.split("/")):
            raise ValueError("invalid file path")
        return value

    @property
    def uri(self) -> str:
        return f"repo://{self.owner}/{self.repo}/sha/{self.commit}/contents/{quote(self.path)}"

    def file_request(self) -> ToolRequest:
        return ToolRequest(
            "get_file_contents",
            {"owner": self.owner, "repo": self.repo, "path": self.path, "sha": self.commit},
            optional=frozenset(("path", "sha")),
            strict_result=True,
        )


@dataclass(frozen=True, slots=True, repr=False)
class File:
    uri: str
    sha256: str


class _Metadata(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    meta: dict[str, object] | None


def parse_github_file(result: CallToolResult) -> File:
    from mcp.types import EmbeddedResource, TextContent, TextResourceContents

    if result.is_error or result.result_type != "complete" or len(result.content) != 2:
        raise ValueError("expected one successful GitHub file")
    summary, block = result.content
    if not isinstance(summary, TextContent) or not re.fullmatch(
        r"successfully downloaded text file \(SHA: [0-9a-f]{40}\)", summary.text
    ):
        raise ValueError("invalid download summary")
    if not isinstance(block, EmbeddedResource) or not isinstance(block.resource, TextResourceContents):
        raise ValueError("expected embedded text")
    resource: Final = block.resource
    metadata: Final = (_Metadata.model_validate(item).meta for item in (result, summary, block, resource))
    if any(meta.get("truncated", False) is not False for meta in metadata if meta):
        raise ValueError("truncated file")
    if not resource.text.endswith("\n"):
        raise ValueError("incomplete or ambiguous file")
    structured: Final[object] = result.model_dump(mode="json", include={"structured_content"}).get("structured_content")
    if structured is not None:
        blocks: Final = [item.model_dump(mode="json", by_alias=True, exclude_none=True) for item in result.content]
        if structured != {"content": blocks}:
            raise ValueError("conflicting GitHub content")
    return File(str(resource.uri), hashlib.sha256(resource.text.encode("utf-8")).hexdigest())
