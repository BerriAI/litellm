import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from pydantic import BaseModel, JsonValue

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustWorkflowRepository


class WorkflowMessage(BaseModel, frozen=True):
    message_id: str
    run_id: str
    role: str
    content: str
    sequence_number: int
    session_id: str | None
    created_at: datetime
    run: None = None


class WorkflowEvent(BaseModel, frozen=True):
    event_id: str
    run_id: str
    event_type: str
    step_name: str
    sequence_number: int
    data: JsonValue
    created_at: datetime
    run: None = None


class WorkflowRun(BaseModel, frozen=True):
    run_id: str
    session_id: str
    workflow_type: str
    status: str
    created_by: str | None
    created_at: datetime
    updated_at: datetime
    input: JsonValue
    output: JsonValue
    metadata: JsonValue
    events: tuple[WorkflowEvent, ...] | None
    messages: None = None


def _document(value: Mapping[str, object] | None) -> str | None:
    return None if value is None else json.dumps(value)


class WorkflowRepository:
    async def create(
        self,
        workflow_type: str,
        owner: str,
        input_data: Mapping[str, object] | None,
        metadata: Mapping[str, object] | None,
    ) -> WorkflowRun:
        row: Final = await rust_database.required_repository(RustWorkflowRepository).create(
            workflow_type, owner, _document(input_data), _document(metadata)
        )
        return WorkflowRun.model_validate_json(row)

    async def find(self, run_id: str, *, latest: bool = False) -> WorkflowRun | None:
        return rust_database.decode(
            WorkflowRun, await rust_database.required_repository(RustWorkflowRepository).find(run_id, latest)
        )

    async def runs(
        self, workflow_type: str | None, statuses: list[str] | None, owner: str | None, limit: int
    ) -> tuple[WorkflowRun, ...]:
        rows: Final = await rust_database.required_repository(RustWorkflowRepository).runs(
            workflow_type, statuses, owner, limit
        )
        return tuple(WorkflowRun.model_validate_json(row) for row in rows)

    async def update(
        self,
        run_id: str,
        status: str | None,
        output: Mapping[str, object] | None,
        metadata: Mapping[str, object] | None,
    ) -> WorkflowRun | None:
        row: Final = await rust_database.required_repository(RustWorkflowRepository).update(
            run_id, status, _document(output), _document(metadata)
        )
        return rust_database.decode(WorkflowRun, row)

    async def append_event(
        self, run_id: str, event_type: str, step_name: str, data: Mapping[str, object] | None, status: str | None
    ) -> WorkflowEvent | None:
        row: Final = await rust_database.required_repository(RustWorkflowRepository).append_event(
            run_id, event_type, step_name, _document(data), status
        )
        return rust_database.decode(WorkflowEvent, row)

    async def append_message(
        self, run_id: str, role: str, content: str, session_id: str | None
    ) -> WorkflowMessage | None:
        row: Final = await rust_database.required_repository(RustWorkflowRepository).append_message(
            run_id, role, content, session_id
        )
        return rust_database.decode(WorkflowMessage, row)

    async def events(self, run_id: str, limit: int) -> tuple[WorkflowEvent, ...]:
        rows: Final = await rust_database.required_repository(RustWorkflowRepository).events(run_id, limit)
        return tuple(WorkflowEvent.model_validate_json(row) for row in rows)

    async def messages(self, run_id: str, limit: int) -> tuple[WorkflowMessage, ...]:
        rows: Final = await rust_database.required_repository(RustWorkflowRepository).messages(run_id, limit)
        return tuple(WorkflowMessage.model_validate_json(row) for row in rows)
