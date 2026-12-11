from collections.abc import Iterator
from datetime import date, datetime, timezone
from typing import Annotated, Final, TypeAlias

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from .sources import Usage


class _Value(BaseModel):
    model_config = ConfigDict(frozen=True)
    stringValue: str | None = None
    intValue: int | None = None
    doubleValue: float | None = None

    def scalar(self) -> str | int | float | None:
        if self.stringValue is not None:
            return self.stringValue
        if self.intValue is not None:
            return self.intValue
        return self.doubleValue


class _Attribute(BaseModel):
    model_config = ConfigDict(frozen=True)
    key: str
    value: _Value


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)
    attributes: tuple[_Attribute, ...] = ()
    body: _Value | None = None
    eventName: str | None = None
    timeUnixNano: int | None = None


class _Scope(BaseModel):
    model_config = ConfigDict(frozen=True)
    logRecords: tuple[_Record, ...] = ()


class _Resource(BaseModel):
    model_config = ConfigDict(frozen=True)
    attributes: tuple[_Attribute, ...] = ()


class _ResourceLogs(BaseModel):
    model_config = ConfigDict(frozen=True)
    scopeLogs: tuple[_Scope, ...] = ()
    resource: _Resource | None = None


class _Export(BaseModel):
    model_config = ConfigDict(frozen=True)
    resourceLogs: tuple[_ResourceLogs, ...] = ()


_Tokens: TypeAlias = Annotated[int, Field(ge=0, le=2**63 - 1)]


class _RequestUsage(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    email: str = Field(validation_alias="user.email", min_length=1, max_length=320)
    model: str = Field(min_length=1, max_length=256)
    cost_usd: float = Field(ge=0)
    input_tokens: _Tokens = 0
    output_tokens: _Tokens = 0
    cache_read_tokens: _Tokens = 0
    cache_creation_tokens: _Tokens = 0
    timestamp: datetime = Field(validation_alias=AliasChoices("event.timestamp", "timestamp"))

    def usage(self) -> Usage:
        return Usage(
            self.email,
            self.model,
            self.cost_usd,
            self.input_tokens,
            self.output_tokens,
            self.cache_read_tokens,
            self.cache_creation_tokens,
            1,
        )


class ClaudeCodeOTelSource:
    def parse(self, body: bytes, *, protobuf: bool) -> Iterator[tuple[date, Usage]]:
        if protobuf:
            from google.protobuf.json_format import MessageToDict
            from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest

            message: Final = ExportLogsServiceRequest.FromString(body)
            export: Final = _Export.model_validate(MessageToDict(message))
            yield from self._usage(export)
            return
        yield from self._usage(_Export.model_validate_json(body))

    @staticmethod
    def _usage(export: _Export) -> Iterator[tuple[date, Usage]]:
        for resource in export.resourceLogs:
            resource_attributes = {
                field.key: field.value.scalar() for field in (resource.resource.attributes if resource.resource else ())
            }
            for scope in resource.scopeLogs:
                for record in scope.logRecords:
                    attributes = {field.key: field.value.scalar() for field in record.attributes}
                    name = (
                        record.eventName
                        or attributes.get("event.name")
                        or (record.body.scalar() if record.body else None)
                    )
                    if name not in ("api_request", "claude_code.api_request"):
                        continue
                    try:
                        request = _RequestUsage.model_validate(
                            {
                                "timestamp": (record.timeUnixNano or 0) / 1_000_000_000,
                                **resource_attributes,
                                **attributes,
                            }
                        )
                    except ValidationError:
                        continue
                    if request.timestamp.tzinfo is not None:
                        yield request.timestamp.astimezone(timezone.utc).date(), request.usage()
