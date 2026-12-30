from collections.abc import Mapping
from contextlib import closing
from importlib import import_module
from typing import Final, Protocol, runtime_checkable

from pydantic import TypeAdapter, ValidationError

from .contracts import MAX_WAIT, UNKNOWN_WAIT, DiscoverySource, Page, ScopeMismatch
from .pages import AgentCoreRuntime, parse
from .replies import RECORD, Retryable, Throttled, retry_seconds


@runtime_checkable
class _STS(Protocol):
    def get_caller_identity(self) -> object: ...
    def close(self) -> None: ...


@runtime_checkable
class _Session(Protocol):
    def client(self, service_name: str, *, region_name: str | None, config: object) -> object: ...


def _aws_delay(headers: Mapping[str, object], absent: int) -> int:
    header: Final = str(headers.get("retry-after", ""))
    milliseconds: Final = str(headers.get("x-amz-retry-after", "")).strip()
    if not milliseconds.isascii() or not milliseconds.isdigit():
        return retry_seconds(header, absent)
    digits: Final = milliseconds.lstrip("0") or "0"
    seconds: Final = min(MAX_WAIT, (int(digits) + 999) // 1000) if len(digits) <= 15 else MAX_WAIT
    return max(seconds, retry_seconds(header, 0))


def read_agentcore(source: DiscoverySource, cursor: str | None) -> tuple[Page, frozenset[str]]:
    boto3: Final = import_module("boto3")
    from botocore.config import Config
    from botocore.exceptions import ClientError, ConnectTimeoutError, HTTPClientError, ReadTimeoutError
    from botocore.exceptions import ConnectionError as AWSConnectionError
    from botocore.parsers import ResponseParserError
    from botocore.retries.standard import RetryContext, ThrottledRetryableChecker

    if not isinstance(boto3, _Session):
        raise TypeError("Missing AWS client")
    config: Final = Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 1})
    try:
        identity: Final = boto3.client("sts", region_name=source.region, config=config)
        if not isinstance(identity, _STS):
            raise TypeError("Missing STS")
        with closing(identity) as sts:
            if _aws_response(sts.get_caller_identity()).get("Account") != source.account:
                raise ScopeMismatch
        runtime: Final = boto3.client("bedrock-agentcore-control", region_name=source.region, config=config)
        if not isinstance(runtime, _AgentCore):
            raise TypeError("Missing AgentCore")
        with closing(runtime) as client:
            return list_runtimes(client, cursor, source)
    except (ResponseParserError, AttributeError):
        # botocore's parsers raise either for a reply of the wrong shape.
        raise ValueError("malformed AWS reply") from None
    except ReadTimeoutError:
        raise TimeoutError from None
    except (AWSConnectionError, ConnectTimeoutError):
        raise Retryable(0) from None
    except HTTPClientError:
        raise OSError from None
    except ClientError as error:
        metadata: Final = RECORD.validate_python(error.response.get("ResponseMetadata", {}))
        status: Final = metadata.get("HTTPStatusCode")
        code: Final = RECORD.validate_python(error.response.get("Error", {})).get("Code")
        headers: Final = RECORD.validate_python(metadata.get("HTTPHeaders", {}))
        if status in (401, 403) or code == "AccessDeniedException":
            raise PermissionError from None
        context: Final = RetryContext(attempt_number=1, parsed_response=error.response)
        if status == 429 or ThrottledRetryableChecker().is_retryable(context):
            raise Throttled(_aws_delay(headers, UNKNOWN_WAIT)) from None
        if isinstance(status, int) and 400 <= status < 500 and status != 408:
            raise ValueError("invalid AgentCore request") from None
        raise Retryable(_aws_delay(headers, 0)) from None


@runtime_checkable
class _AgentCore(Protocol):
    def close(self) -> None: ...
    def list_agent_runtimes(self, *, maxResults: int, nextToken: str = ...) -> object: ...
    def get_agent_runtime(self, *, agentRuntimeId: str, agentRuntimeVersion: str) -> object: ...


_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _aws_response(response: object) -> Mapping[str, object]:
    record: Final = RECORD.validate_python(response)
    metadata: Final = RECORD.validate_python(record.get("ResponseMetadata"))
    if metadata.get("HTTPStatusCode") != 200:
        raise ValueError("unexpected AWS status")
    return record


def _supported(client: _AgentCore, row: AgentCoreRuntime) -> bool:
    identity: Final = row.agentRuntimeId
    version: Final = row.agentRuntimeVersion
    detail: Final = _aws_response(client.get_agent_runtime(agentRuntimeId=identity, agentRuntimeVersion=version))
    if (
        "error" in detail
        or (detail.get("agentRuntimeArn"), detail.get("agentRuntimeName"))
        != (row.agentRuntimeArn, row.agentRuntimeName)
        or (detail.get("agentRuntimeId"), detail.get("agentRuntimeVersion")) != (identity, version)
    ):
        raise ValueError("runtime changed during discovery")
    config: Final = detail.get("protocolConfiguration")
    protocol: Final = (
        RECORD.validate_python(config).get("serverProtocol") if "protocolConfiguration" in detail else "HTTP"
    )
    if protocol == "MCP":
        return False
    if protocol not in ("HTTP", "A2A", "AGUI"):
        raise ValueError("unknown agent runtime protocol")
    return True


def list_runtimes(client: _AgentCore, cursor: str | None, source: DiscoverySource) -> tuple[Page, frozenset[str]]:
    params: Final = {"nextToken": cursor} if cursor else {}
    listing: Final = _aws_response(client.list_agent_runtimes(maxResults=4, **params))
    raw: Final = listing.get("agentRuntimes")
    if "error" in listing or not isinstance(raw, list):
        raise ValueError("invalid runtime listing")
    try:
        rows: Final = _ROWS.validate_python(raw)
        if len(rows) > 4 or any("error" in row for row in rows):
            raise ValueError("invalid runtime listing")
        entries: Final = tuple(AgentCoreRuntime.model_validate(row) for row in rows)
    except ValidationError as exc:
        raise ValueError("invalid runtime row") from exc
    for entry in entries:
        entry.check_scope(source)
    ids: Final = frozenset(row.agentRuntimeId for row in entries)
    if len(ids) != len(entries):
        raise ValueError("duplicate runtime")
    agents: Final = [row.model_dump() for row in entries if _supported(client, row)]
    page: Final = parse(source, cursor, {"agentRuntimes": agents, "nextToken": listing.get("nextToken")})
    return page, ids
