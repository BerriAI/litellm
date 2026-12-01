"""Exploration: POST /v1/chat/completions as one loop over named steps.

Mounted at /explore/v1/chat/completions only when LITELLM_EXPLORE_CHAT_STEP_LOOP=true.
Every step is a thin entry point into the code that does that work today.
"""

from typing import Final

from fastapi import APIRouter, Request, Response

from litellm.proxy.chat_step_loop import steps
from litellm.proxy.chat_step_loop.steps import ChatRequest, Step

CHAT_STEPS: Final[tuple[Step, ...]] = (
    # 1. Auth. Finds the key or JWT, checks the route is allowed for it, checks the key may call the
    #    requested model, and enforces key, team, user and org budgets.
    #    Entry point: litellm/proxy/auth/user_api_key_auth.py (budgets live in auth_checks.common_checks).
    steps.authenticate,
    # 2. Read the body. Parses the JSON and stamps who is calling into request metadata.
    #    Entry point: litellm/proxy/common_utils/http_parsing_utils.py.
    steps.read_body,
    # 3. Prepare the request. Adds proxy metadata, applies key and team model aliases, creates the
    #    logging object that later steps report cost and failures to.
    # 4. Enforce limits and pre-call guardrails. Rate limits, tag budgets and guardrails that can
    #    rewrite or reject the prompt. Steps 3 and 4 are one function today, so they are one step here.
    #    Entry points: litellm_pre_call_utils.add_litellm_data_to_request, ProxyLogging.pre_call_hook.
    steps.prepare_and_enforce_limits,
    # 5. Route. Picks whether the call goes through the router (model group, load balancing, fallbacks)
    #    or straight to the SDK. Entry point: litellm/proxy/route_llm_request.py.
    steps.route,
    # 6. Call the model. The router picks a deployment, the request is translated to the provider's
    #    format, sent, and the provider's response is parsed back to the OpenAI shape. During-call
    #    guardrails run next to it. These four are nested inside Router.acompletion today.
    #    Entry points: litellm/router.py, litellm/main.py, litellm/llms/<provider>/chat/transformation.py.
    steps.call_model,
    # 7. Price the response. Works out what the call cost from the parsed usage.
    #    Entry point: litellm/proxy/spend_tracking/cost_finalization.py.
    steps.price_response,
    # 8. Post-call guardrails. Can rewrite or block the model's answer.
    #    Entry point: ProxyLogging.post_call_success_hook in litellm/proxy/utils.py.
    steps.run_post_call_guardrails,
    # 9. Record spend. Commits the cost against the key, team, user and org budgets.
    #    Entry point: litellm/proxy/spend_tracking/cost_finalization.py.
    steps.record_spend,
    # 10. Respond. Sets the x-litellm-* headers and returns JSON, or starts the SSE stream.
    #     Entry point: litellm/proxy/common_request_processing.py.
    steps.respond,
)

router: Final = APIRouter()


@router.post("/explore/v1/chat/completions", tags=["chat/completions"], include_in_schema=False)
async def chat_completion_step_loop(request: Request, fastapi_response: Response) -> object:
    received: Final = ChatRequest(request=steps.as_chat_completions_request(request), fastapi_response=fastapi_response)
    state = received  # rebind-ok: each step returns the next state
    try:
        for step in CHAT_STEPS:
            state = await step(state)
    except Exception as e:  # noqa: BLE001  # every step failure is mapped to the OpenAI error shape in one place
        await steps.fail(state, e)
    finally:
        steps.flush_logs(state)
    return state.client_response
