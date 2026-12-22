"""A ``Span`` that keeps a post-``end()`` attribute write observable.

The SDK drops an attribute write that arrives after ``Span.end()`` and only logs
``Setting attribute on ended span.``; asserting on the span's attributes or on that
log text therefore cannot tell a guarded caller from an unguarded one. This probe
delegates everything to a real SDK span -- so its context, parenting and recording
state stay real -- and records the keys written after it ended, which is exactly the
behaviour the ended-span guard is meant to remove.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from opentelemetry.trace import Span, SpanContext, Status
from opentelemetry.util.types import AttributeValue

SpanEndTime = int | None
RecordedWrite = tuple[str, AttributeValue]


class EndedSpanProbe(Span):
    """Real SDK span plus a record of the attribute writes it got after ending."""

    def __init__(self, span: Span) -> None:
        self._span: Final = span
        self.writes_after_end: list[RecordedWrite] = []

    @property
    def ended(self) -> bool:
        return not self._span.is_recording()

    @property
    def attributes(self) -> Mapping[str, AttributeValue]:
        """The SDK span's attributes, for assertions about the recording phase."""
        return self._span.attributes  # pyright: ignore[reportAttributeAccessIssue]  # SDK Span, not the ABC

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        if self.ended:
            self.writes_after_end.append((key, value))
            return
        self._span.set_attribute(key, value)

    def set_attributes(self, attributes: Mapping[str, AttributeValue]) -> None:
        for key, value in (attributes or {}).items():
            self.set_attribute(key, value)

    def end(self, end_time: SpanEndTime = None) -> None:
        self._span.end(end_time=end_time)

    def is_recording(self) -> bool:
        return self._span.is_recording()

    def get_span_context(self) -> SpanContext:
        return self._span.get_span_context()

    def update_name(self, name: str) -> None:
        self._span.update_name(name)

    def set_status(self, status: Status, description: str | None = None) -> None:
        self._span.set_status(status, description=description)

    def add_event(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
        timestamp: SpanEndTime = None,
    ) -> None:
        self._span.add_event(name, attributes=attributes, timestamp=timestamp)

    def add_link(self, context: SpanContext, attributes: Mapping[str, AttributeValue] | None = None) -> None:
        self._span.add_link(context, attributes=attributes)

    def record_exception(
        self,
        exception: BaseException,
        attributes: Mapping[str, AttributeValue] | None = None,
        timestamp: SpanEndTime = None,
        escaped: bool = False,
    ) -> None:
        self._span.record_exception(exception, attributes=attributes, timestamp=timestamp, escaped=escaped)
