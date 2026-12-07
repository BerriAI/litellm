import asyncio
import ipaddress
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Final, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, JsonValue, TypeAdapter, ValidationError, field_validator
from typing_extensions import ReadOnly, TypedDict

from litellm.proxy.mcp_server.utils import JSONLeafPath, json_string_leaves, json_unrewritable_labels
from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel

_ARTIFACT: Final = re.compile(r"""(?:https?://|\bdata:)[^\s<>"'`]+""", re.IGNORECASE)
_DNS_NAME: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*")
_FILE_FIELDS: Final = frozenset(("base64", "file_base64", "file_data", "content_base64", "data_base64"))
_DOMAIN_FIELDS: Final = frozenset(("domain", "host", "hostname"))
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def _canonical_host(value: str) -> str:
    host: Final = value.removesuffix(".")
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        if "%" in host:
            raise ValueError("Invalid domain") from None
    encoded: Final = host.encode("idna").decode("ascii").lower()
    if len(encoded) > 253 or not _DNS_NAME.fullmatch(encoded) or encoded.rsplit(".", 1)[-1].isdigit():
        raise ValueError("Invalid domain")
    return encoded


class MCPDataProtectionConfig(GuardrailConfigModel[BaseModel]):
    model_config = ConfigDict(frozen=True)

    allowed_domains: tuple[str, ...] | None = Field(default=None, description="Allowed hosts and their subdomains")
    blocked_domains: tuple[str, ...] = Field(default=(), description="Blocked hosts and their subdomains")
    block_inline_files: bool = Field(default=False, description="Block data URIs and explicit base64 file fields")
    scanner_api_base: HttpUrl | None = Field(default=None, description="Full URL of the trusted malware scanner")
    scanner_fail_closed: bool = Field(
        default=True, description="Block if the configured scanner cannot return a verdict"
    )
    quarantine_webhook_url: HttpUrl | None = Field(default=None, description="Trusted manual review webhook URL")
    timeout: float = Field(default=5, gt=0, allow_inf_nan=False, description="Seconds per outbound request")

    @staticmethod
    def ui_friendly_name() -> str:
        return "MCP Data Protection"

    @field_validator("allowed_domains", "blocked_domains")
    @classmethod
    def normalize_domains(cls, domains: tuple[str, ...] | None) -> tuple[str, ...] | None:
        return tuple(_canonical_host(domain) for domain in domains) if domains is not None else None

    @field_validator("scanner_api_base", "quarantine_webhook_url")
    @classmethod
    def reject_endpoint_credentials(cls, url: HttpUrl | None) -> HttpUrl | None:
        if url is not None and any(part is not None for part in (url.username, url.password, url.fragment)):
            raise ValueError("Endpoints must not contain user information or fragments")
        return url


class InlineFile(TypedDict):
    encoding: ReadOnly[Literal["base64", "data_uri"]]
    data: ReadOnly[str]


class ScannerVerdict(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    malicious: bool


@dataclass(frozen=True, slots=True)
class Findings:
    reason: str
    blocked_content: bool = True


def _text_value(text: str) -> JsonValue:
    if text.lstrip().startswith(("{", "[")):
        try:
            return _JSON.validate_json(text)
        except ValidationError:
            return text
    return text


def output_values(texts: tuple[str, ...], structured_content: object) -> tuple[object, ...]:
    return (structured_content, *(_text_value(text) for text in texts))


def _matches_domain(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def _url_host(url: str) -> str:
    if "\\" in url:
        raise ValueError("Ambiguous URL")
    parsed: Final = urlsplit(url)
    if not parsed.hostname:
        raise ValueError("Missing URL host")
    return _canonical_host(parsed.hostname)


def _field_name(path: JSONLeafPath) -> str:
    return path[-1].lower() if path and isinstance(path[-1], str) else ""


def _file_values(leaves: tuple[tuple[JSONLeafPath, str], ...]) -> Iterator[InlineFile]:
    for path, value in leaves:
        if not value:
            continue
        for match in _ARTIFACT.finditer(value):
            token = match.group()
            if token.lower().startswith("data:"):
                yield InlineFile(encoding="data_uri", data=token)
        if _field_name(path) in _FILE_FIELDS and not value.lower().startswith("data:"):
            yield InlineFile(encoding="base64", data=value)


def _urls(leaves: tuple[tuple[JSONLeafPath, str], ...]) -> Iterator[str]:
    for path, value in leaves:
        if (
            _field_name(path) in _DOMAIN_FIELDS
            and value.strip()
            and not value.lower().startswith(("https://", "http://"))
        ):
            yield "https://" + value.strip()
            continue
        for match in _ARTIFACT.finditer(value):
            token = match.group()
            if token.lower().startswith(("http://", "https://")):
                yield token.rstrip(".,;!?)}")


class MCPDataProtectionPolicy:
    def __init__(self, config: MCPDataProtectionConfig, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self.transport = transport

    async def post(self, endpoint: HttpUrl, payload: object) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=self.transport, trust_env=False, follow_redirects=False, timeout=self.config.timeout
        ) as client:
            response: Final = await asyncio.wait_for(client.post(str(endpoint), json=payload), self.config.timeout)
            return response.raise_for_status()

    def _blocked_domain(self, urls: tuple[str, ...]) -> Findings | None:
        for url in urls:
            try:
                host = _url_host(url)
            except ValueError:
                return Findings("Invalid or ambiguous URL host")
            if _matches_domain(host, self.config.blocked_domains):
                return Findings("Destination domain is blocked")
            if self.config.allowed_domains is not None and not _matches_domain(host, self.config.allowed_domains):
                return Findings("Destination domain is not allowed")
        return None

    async def inspect(self, values: tuple[object, ...]) -> Findings | None:
        groups: Final = tuple(json_string_leaves(value) for value in values)
        labels: Final = tuple(json_unrewritable_labels(value) for value in values)
        if any(group is None for group in (*groups, *labels)):
            return Findings("MCP content exceeds the inspection depth limit", blocked_content=False)
        flattened_labels: Final = chain.from_iterable(group for group in labels if group is not None)
        leaves: Final = tuple(
            chain(
                chain.from_iterable(group for group in groups if group is not None),
                (((), label) for label in flattened_labels),
            )
        )
        urls: Final = tuple(dict.fromkeys(_urls(leaves)))
        blocked: Final = self._blocked_domain(urls)
        if blocked is not None:
            return blocked
        files: Final = tuple(_file_values(leaves))
        if self.config.block_inline_files and files:
            return Findings("Inline files are blocked")
        if self.config.scanner_api_base is None or not (urls or files):
            return None
        return await self._scan(self.config.scanner_api_base, urls, files)

    async def _scan(self, endpoint: HttpUrl, urls: tuple[str, ...], files: tuple[InlineFile, ...]) -> Findings | None:
        try:
            response: Final = await self.post(endpoint, {"urls": urls, "files": files})
            verdict: Final = ScannerVerdict.model_validate_json(response.content)
        except (httpx.HTTPError, httpx.InvalidURL, asyncio.TimeoutError, ValidationError):
            if self.config.scanner_fail_closed:
                return Findings("Malware scanner unavailable", blocked_content=False)
            return None
        return Findings("Malware scanner flagged MCP content") if verdict.malicious else None
