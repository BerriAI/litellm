"""The HTTP side of change requests: reading a body, and answering a refusal. No route exists while they are off."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Annotated, Final, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ValidationError
from typing_extensions import override

from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.change_request_route import ChangeRequestGatedRoute
from litellm.proxy.agent_endpoints.change_requests import AgentChangeSummary, Submit, invalid_field, propose
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.proxy.utils import get_custom_url

_NOT_JSON: Final = Refused("invalid_body", "Send a JSON object.", "body")


def _refuse(refusal: Refused) -> NoReturn:
    # A missing change or agent looks exactly like a missing route.
    detail: Final = "Not Found" if refusal.code == "not_found" else refusal.detail
    raise HTTPException(refusal.status, detail=detail)


class _JsonRoute(ChangeRequestGatedRoute):
    """Answers a body that is not JSON in the shape of every other refusal here."""

    @override
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()

        async def handle(request: Request) -> Response:
            # Reading a form first keeps its bytes readable after authentication has parsed it.
            if is_form_content_type(request.headers.get("content-type", "")):
                await request.body()
            try:
                return await handler(request)
            except ProxyException as exc:
                if (exc.code, exc.param) != ("400", "request_body"):
                    raise
                _refuse(_NOT_JSON)

        return handle


async def _caller(
    request: Request,
    auth: Annotated[
        UserAPIKeyAuth,
        Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
    ],
) -> UserAPIKeyAuth:
    """The authenticated caller. A form is refused only now, so that a missing key answers as it does elsewhere."""
    if is_form_content_type(request.headers.get("content-type", "")) and await request.body():
        _refuse(_NOT_JSON)
    return auth


router: Final = APIRouter(route_class=_JsonRoute, tags=["Agent change requests"])


@router.post(
    "/v1/change_requests",
    status_code=201,
    openapi_extra={"requestBody": {"content": {"application/json": {"schema": Submit.model_json_schema()}}}},
)
async def propose_agent_change(
    request: Request,
    auth: Annotated[UserAPIKeyAuth, Depends(_caller)],
) -> AgentChangeSummary:
    """Propose a change to an agent, for an admin to review."""
    from litellm.proxy.proxy_server import prisma_client

    await check_feature_access_for_user(auth, "agents")
    if prisma_client is None:
        _refuse(Refused("store_unavailable", "Change requests require a database."))
    try:
        submitted: Final = Submit.model_validate_json(await request.body(), strict=True)
    except ValidationError as exc:
        _refuse(invalid_field(exc))
    stored: Final = await propose(prisma_client, auth, submitted, proxy_url=get_custom_url(str(request.base_url)))
    if isinstance(stored, Refused):
        _refuse(stored)
    return stored
