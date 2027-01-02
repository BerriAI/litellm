"""
SSE Stream Iterator for LangGraph.

Handles Server-Sent Events (SSE) streaming responses from LangGraph.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

_DECODED_JSON: Final = TypeAdapter(object)


def _as_list(value: object) -> Sequence[object] | None:
    if isinstance(value, list):
        return value
    return None


def _as_dict(value: object) -> Mapping[object, object] | None:
    if isinstance(value, dict):
        return value
    return None


class LangGraphSSEStreamIterator:
    """
    Iterator for LangGraph SSE streaming responses.
    Supports both sync and async iteration.

    LangGraph stream format with stream_mode="messages-tuple":
    Each SSE event is a tuple: (event_type, data)
    Common event types: "messages", "metadata"
    """

    def __init__(self, response: httpx.Response, model: str) -> None:
        self.response = response
        self.model = model
        self.finished = False
        self.line_iterator = None
        self.async_line_iterator = None

    def __iter__(self):
        """Initialize sync iteration."""
        self.line_iterator = iter_sse_lines(self.response.iter_text())
        return self

    def __aiter__(self):
        """Initialize async iteration once; CustomStreamWrapper re-enters `async for` on every chunk."""
        if self.async_line_iterator is None:
            self.async_line_iterator = aiter_sse_lines(self.response.aiter_text())
        return self

    def _parse_sse_line(self, line: str) -> ModelResponseStream | None:
        """
        Parse a single SSE line and return a ModelResponse chunk if applicable.

        LangGraph SSE format can vary:
        - data: [...] (tuple format)
        - event: ...\ndata: ...
        """
        line = line.strip()
        if not line:
            return None

        # Handle SSE data lines
        if line.startswith("data:"):
            json_str: Final = line[5:].strip()
            if not json_str:
                return None

            try:
                data: Final = _DECODED_JSON.validate_python(json.loads(json_str))
                return self._process_data(data)
            except json.JSONDecodeError:
                verbose_logger.debug("Skipping non-JSON SSE line: %s", line[:100])
                return None

        return None

    def _process_data(self, data: object) -> ModelResponseStream | None:
        """
        Process parsed data from SSE stream.

        LangGraph uses tuple format: [event_type, payload]
        """
        items: Final = _as_list(data)
        fields: Final = _as_dict(data)
        # Handle tuple format: ["messages", ...]
        if items is not None and len(items) >= 2:
            event_type: Final = items[0]
            payload: Final = items[1]

            if event_type == "messages":
                return self._process_messages_event(payload)
            elif event_type == "metadata":
                # Metadata event, might contain usage info
                return self._process_metadata_event(payload)

        # Handle dict format (alternative response format)
        elif isinstance(data, dict):
            if fields is not None and "content" in fields:
                return self._create_content_chunk(fields.get("content", ""))
            elif "messages" in data:
                messages: Final = data.get("messages", [])
                if messages:
                    last_msg: Final = messages[-1]
                    if isinstance(last_msg, dict) and last_msg.get("type") == "ai":
                        return self._create_content_chunk(last_msg.get("content", ""))

        return None

    def _process_messages_event(self, payload: object) -> ModelResponseStream | None:
        """
        Process a messages event from the stream.

        payload format: [[message_object, metadata], ...]
        """
        items: Final = _as_list(payload)
        if items is not None:
            for item in items:
                entry = _as_list(item)
                item_fields = _as_dict(item)
                if entry is not None and len(entry) >= 1:
                    msg = _as_dict(entry[0])
                    if msg is not None:
                        msg_type = msg.get("type", "")
                        content = msg.get("content", "")

                        # Only return AI messages with content
                        if msg_type == "ai" and content or msg_type == "AIMessageChunk" and content:
                            return self._create_content_chunk(content)
                elif item_fields is not None:
                    msg_type = item_fields.get("type", "")
                    content = item_fields.get("content", "")
                    if msg_type in ("ai", "AIMessageChunk") and content:
                        return self._create_content_chunk(content)

        return None

    def _process_metadata_event(self, payload: object) -> ModelResponseStream | None:
        """
        Process a metadata event, which may signal the end of the stream.
        """
        if isinstance(payload, dict):
            # Check if this is a final event
            if "run_id" in payload:
                self.finished = True
                return self._create_final_chunk()
        return None

    def _create_content_chunk(self, text: object) -> ModelResponseStream:
        """Create a ModelResponseStream chunk with content."""
        chunk: Final = ModelResponseStream(
            id=f"chatcmpl-{uuid.uuid4()}",
            created=0,
            model=self.model,
            object="chat.completion.chunk",
        )

        chunk.choices = [
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content=text, role="assistant"),
            )
        ]

        return chunk

    def _create_final_chunk(self) -> ModelResponseStream:
        """Create a final ModelResponseStream chunk with finish_reason."""
        chunk: Final = ModelResponseStream(
            id=f"chatcmpl-{uuid.uuid4()}",
            created=0,
            model=self.model,
            object="chat.completion.chunk",
        )

        chunk.choices = [
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(),
            )
        ]

        return chunk

    def __next__(self) -> ModelResponseStream:
        """Sync iteration - parse SSE events and yield ModelResponse chunks."""
        try:
            if self.line_iterator is None:
                raise StopIteration

            for line in self.line_iterator:
                result = self._parse_sse_line(line)
                if result is not None:
                    return result

            # Stream ended naturally - send final chunk if not already finished
            if not self.finished:
                self.finished = True
                return self._create_final_chunk()

            raise StopIteration

        except StopIteration:
            raise
        except httpx.StreamConsumed:
            raise StopIteration
        except httpx.StreamClosed:
            raise StopIteration
        except Exception as e:
            verbose_logger.error("Error in LangGraph SSE stream: %s", e)
            raise StopIteration

    async def __anext__(self) -> ModelResponseStream:
        """Async iteration - parse SSE events and yield ModelResponse chunks."""
        try:
            if self.async_line_iterator is None:
                raise StopAsyncIteration

            async for line in self.async_line_iterator:
                result = self._parse_sse_line(line)
                if result is not None:
                    return result

            # Stream ended naturally - send final chunk if not already finished
            if not self.finished:
                self.finished = True
                return self._create_final_chunk()

            raise StopAsyncIteration

        except StopAsyncIteration:
            raise
        except httpx.StreamConsumed:
            raise StopAsyncIteration
        except httpx.StreamClosed:
            raise StopAsyncIteration
        except Exception as e:
            verbose_logger.error("Error in LangGraph SSE stream: %s", e)
            raise StopAsyncIteration
