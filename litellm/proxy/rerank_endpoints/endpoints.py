#### Rerank Endpoints #####

import asyncio
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import *
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    await_llm_call_beside_during_call_hook,
    log_llm_api_exception,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.http_parsing_utils import read_json_route_object
from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse
from litellm.proxy.common_utils.openai_error_payload import (
    error_status_code,
    litellm_call_id_headers,
    openai_error_param,
    openai_error_type,
    relayable_raised_headers,
    under_caller_headers,
)
from litellm.types.utils import CallTypes

router: Final = APIRouter()
_DECODED_JSON: Final = TypeAdapter(object)
_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])


@router.post(
    "/v2/rerank",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["rerank"],
)
@router.post(
    "/v1/rerank",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["rerank"],
)
@router.post(
    "/rerank",
    dependencies=[Depends(user_api_key_auth)],
    response_class=MeteorJSONResponse,
    tags=["rerank"],
)
async def rerank(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get("x-litellm-call-id"))
    data = {"litellm_call_id": litellm_call_id}
    try:
        parsed: Final = await read_json_route_object(request)
        data = {**parsed, "litellm_call_id": litellm_call_id}  # rebind-ok: keep ID on error

        # Include original request and headers in the data
        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        ### CALL HOOKS ### - modify incoming data / reject request before calling the model
        data = await proxy_logging_obj.pre_call_hook(user_api_key_dict=user_api_key_dict, data=data, call_type="rerank")

        cancel_on_disconnect: Final = bool(general_settings.get("cancel_on_disconnect", False))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # untyped general_settings
        if cancel_on_disconnect:
            logging_obj, data = litellm.utils.function_setup(  # rebind-ok: the except block logs this request data
                original_function=CallTypes.arerank.value,
                rules_obj=litellm.utils.Rules(),
                start_time=datetime.now(),  # noqa: DTZ005  # Logging subtracts it from naive end times
                **data,  # pyright: ignore[reportUnknownArgumentType]  # pre_call_hook returns an untyped dict
            )
            data["litellm_logging_obj"] = logging_obj

        async def start_llm_call() -> "asyncio.Task[object]":
            llm_call: Final = await route_request(
                data=data,
                route_type="arerank",
                llm_router=llm_router,
                user_model=user_model,
            )
            return asyncio.ensure_future(llm_call)

        request_fields: Final = _REQUEST_FIELDS.validate_python(data)
        request_logging_obj: Final = request_fields.get("litellm_logging_obj")
        response: Final = _DECODED_JSON.validate_python(
            await await_llm_call_beside_during_call_hook(
                request,
                proxy_logging_obj.during_call_hook(
                    data={**request_fields}, user_api_key_dict=user_api_key_dict, call_type="rerank"
                ),
                start_llm_call,
                watch_disconnect=cancel_on_disconnect,
                logging_obj=request_logging_obj if isinstance(request_logging_obj, LiteLLMLoggingObj) else None,
            )
        )

        ### ALERTING ###
        asyncio.create_task(proxy_logging_obj.update_request_status(litellm_call_id=litellm_call_id, status="success"))

        ### RESPONSE HEADERS ###
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""
        additional_headers: Final = hidden_params.get("additional_headers", None) or {}
        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                call_id=hidden_params.get("litellm_call_id", None) or litellm_call_id,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                response_cost=hidden_params.get("response_cost", None),
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                request_data=data,
                hidden_params=hidden_params,
                **additional_headers,
            )
        )

        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=CallTypes.arerank.value,
        )
        log_llm_api_exception(e, litellm_call_id)
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=under_caller_headers(
                    relayable_raised_headers(e), litellm_call_id_headers(litellm_call_id) or {}
                ),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        else:
            error_msg: Final = f"{e}"
            raise ProxyException(
                message=getattr(e, "message", error_msg),
                type=openai_error_type(e, error_status_code(e, 500)),
                param=openai_error_param(e),
                headers=under_caller_headers(
                    relayable_raised_headers(e), litellm_call_id_headers(litellm_call_id) or {}
                ),
                code=error_status_code(e, 500),
            )
