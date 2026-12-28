"""
WORKFLOW RUN MANAGEMENT

Generic durable state tracking for agents and automated workflows.

POST   /v1/workflows/runs                       - Create a workflow run
GET    /v1/workflows/runs                       - List runs (filter by type, status)
GET    /v1/workflows/runs/{run_id}              - Get run with latest event
PATCH  /v1/workflows/runs/{run_id}              - Update status, metadata, output
POST   /v1/workflows/runs/{run_id}/events       - Append event (updates run status)
GET    /v1/workflows/runs/{run_id}/events       - Full event log
POST   /v1/workflows/runs/{run_id}/messages     - Append conversation message
GET    /v1/workflows/runs/{run_id}/messages     - Fetch conversation history
"""

from collections.abc import Mapping
from typing import Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import (
    CommonProxyErrors,
    LitellmUserRoles,
    UserAPIKeyAuth,
    user_api_key_has_admin_view,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.repositories import transactions
from litellm.repositories.workflow_repository import WorkflowRepository, WorkflowRun
from litellm.types.llms.base import LiteLLMBaseModel

router: Final = APIRouter()

_MAX_SEQUENCE_RETRIES: Final = 5


def _is_admin(user_api_key_dict: UserAPIKeyAuth) -> bool:
    return user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value


def _read_scope_caller(user_api_key_dict: UserAPIKeyAuth) -> UserAPIKeyAuth | None:
    return None if user_api_key_has_admin_view(user_api_key_dict) else user_api_key_dict


def _caller_key(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """Return the hashed key token when it identifies the caller's own scope."""
    return None if user_api_key_dict.impersonated_by is not None else user_api_key_dict.token


# Status transitions driven by event_type
_EVENT_STATUS_MAP: Final[Mapping[str, str]] = {
    "step.started": "running",
    "step.failed": "failed",
    "hook.waiting": "paused",
    "hook.received": "running",
}


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class WorkflowRunCreateRequest(LiteLLMBaseModel):
    workflow_type: str
    input: Mapping[str, object] | None = None
    metadata: Mapping[str, object] | None = None


WorkflowRunStatus = Literal["pending", "running", "paused", "completed", "failed"]


class WorkflowRunUpdateRequest(LiteLLMBaseModel):
    status: WorkflowRunStatus | None = None
    output: Mapping[str, object] | None = None
    metadata: Mapping[str, object] | None = None


class WorkflowEventCreateRequest(LiteLLMBaseModel):
    event_type: str
    step_name: str
    data: Mapping[str, object] | None = None


class WorkflowMessageCreateRequest(LiteLLMBaseModel):
    role: str
    content: str
    session_id: str | None = None


async def _require_run(
    run_id: str, user_api_key_dict: UserAPIKeyAuth | None = None, *, latest: bool = False
) -> WorkflowRun:
    run: Final = await WorkflowRepository().find(run_id, latest=latest)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    if user_api_key_dict is not None and not _is_admin(user_api_key_dict):
        caller: Final = _caller_key(user_api_key_dict)
        if not caller or run.created_by != caller:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return run


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/v1/workflows/runs",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def create_workflow_run(
    data: WorkflowRunCreateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Create a new workflow run. Returns run_id and session_id.

    The caller's API key token is stored as created_by so that non-admin keys
    can only see and modify their own runs.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    caller: Final = _caller_key(user_api_key_dict)
    if caller is None:
        raise HTTPException(status_code=403, detail="Impersonated callers cannot create workflow runs.")
    try:
        return await WorkflowRepository().create(data.workflow_type, caller, data.input, data.metadata)
    except Exception as e:
        verbose_proxy_logger.exception("Error creating workflow run: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/v1/workflows/runs",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def list_workflow_runs(
    workflow_type: str | None = Query(None),
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=250),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """List workflow runs. Filter by workflow_type and/or status.

    Non-admin callers only see runs created by their own API key.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    scoped: Final = _read_scope_caller(user_api_key_dict)
    owner: Final = _caller_key(scoped) if scoped is not None else None
    if scoped is not None and owner is None:
        return {"runs": (), "count": 0}
    statuses: Final = [value.strip() for value in status.split(",")] if status else None
    try:
        runs: Final = await WorkflowRepository().runs(workflow_type or None, statuses, owner, limit)
        return {"runs": runs, "count": len(runs)}
    except Exception as e:
        verbose_proxy_logger.exception("Error listing workflow runs: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/v1/workflows/runs/{run_id}",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_workflow_run(
    run_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Get a workflow run with its most recent event."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    try:
        return await _require_run(run_id, _read_scope_caller(user_api_key_dict), latest=True)
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error getting workflow run: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.patch(
    "/v1/workflows/runs/{run_id}",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_workflow_run(
    run_id: str,
    data: WorkflowRunUpdateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Update status, metadata, or output on a workflow run."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    if data.status is None and data.output is None and data.metadata is None:
        raise HTTPException(status_code=400, detail="No fields to update")

    await _require_run(run_id, user_api_key_dict)

    try:
        run: Final = await WorkflowRepository().update(run_id, data.status, data.output, data.metadata)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return run
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error updating workflow run: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/v1/workflows/runs/{run_id}/events",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def append_workflow_event(
    run_id: str,
    data: WorkflowEventCreateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Append an event to the run's event log. Also updates run.status if event_type maps to a status.

    Sequence numbers use optimistic concurrency: on a unique-constraint collision
    (concurrent append), retries up to _MAX_SEQUENCE_RETRIES times with a fresh MAX+1.
    The event+status update is atomic in a single DB transaction.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    await _require_run(run_id, user_api_key_dict)

    new_status: Final = _EVENT_STATUS_MAP.get(data.event_type)

    for _ in range(_MAX_SEQUENCE_RETRIES):
        try:
            return await WorkflowRepository().append_event(
                run_id, data.event_type, data.step_name, data.data, new_status
            )
        except transactions.UniqueViolation:
            continue
        except Exception as e:
            verbose_proxy_logger.exception("Error appending workflow event: %s", e)
            raise HTTPException(status_code=500, detail=str(e)) from e
    verbose_proxy_logger.error("Sequence number collision after %d retries for run %s", _MAX_SEQUENCE_RETRIES, run_id)
    raise HTTPException(status_code=409, detail="Concurrent write conflict — please retry")


@router.get(
    "/v1/workflows/runs/{run_id}/events",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def list_workflow_events(
    run_id: str,
    limit: int = Query(100, ge=1, le=500),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Fetch event log for a run, ordered by sequence_number. Default limit 100, max 500."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    await _require_run(run_id, _read_scope_caller(user_api_key_dict))

    try:
        events: Final = await WorkflowRepository().events(run_id, limit)
        return {"events": events, "count": len(events)}
    except Exception as e:
        verbose_proxy_logger.exception("Error listing workflow events: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/v1/workflows/runs/{run_id}/messages",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def append_workflow_message(
    run_id: str,
    data: WorkflowMessageCreateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Append a conversation message. Stores full content (not truncated).

    Uses optimistic concurrency for sequence numbers.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    await _require_run(run_id, user_api_key_dict)

    for _ in range(_MAX_SEQUENCE_RETRIES):
        try:
            return await WorkflowRepository().append_message(run_id, data.role, data.content, data.session_id)
        except transactions.UniqueViolation:
            continue
        except Exception as e:
            verbose_proxy_logger.exception("Error appending workflow message: %s", e)
            raise HTTPException(status_code=500, detail=str(e)) from e
    verbose_proxy_logger.error("Sequence number collision after %d retries for run %s", _MAX_SEQUENCE_RETRIES, run_id)
    raise HTTPException(status_code=409, detail="Concurrent write conflict — please retry")


@router.get(
    "/v1/workflows/runs/{run_id}/messages",
    tags=["workflow management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def list_workflow_messages(
    run_id: str,
    limit: int = Query(100, ge=1, le=500),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Fetch conversation history for a run, ordered by sequence_number. Default limit 100, max 500."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    await _require_run(run_id, _read_scope_caller(user_api_key_dict))

    try:
        messages: Final = await WorkflowRepository().messages(run_id, limit)
        return {"messages": messages, "count": len(messages)}
    except Exception as e:
        verbose_proxy_logger.exception("Error listing workflow messages: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
