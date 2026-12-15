import json
import uuid
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

USER_MAX_BUDGET: Final = 37.5
SPEND_AND_BUDGET_FIELDS: Final = (
    "user_api_key_user_spend",
    "user_api_key_user_max_budget",
    "user_api_key_user_table_max_budget",
    "user_api_key_team_spend",
    "user_api_key_team_max_budget",
    "user_api_key_spend",
    "user_api_key_max_budget",
)


def _completion(_request: Request) -> Reply:
    return Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-posthog",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            }
        ).encode()
    )


def test_posthog_event_leaves_out_the_callers_user_spend_and_budget(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "posthog" + uuid.uuid4().hex
    posthog_batches: Final[list[Request]] = []  # mutable-ok: drain() empties the sink, polls keep earlier batches
    generic_batches: Final[list[Request]] = []  # mutable-ok: drain() empties the sink, polls keep earlier batches

    with (
        wire_server(_completion) as provider,
        wire_server(lambda _request: Reply()) as posthog,
        wire_server(lambda _request: Reply()) as generic,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {"callbacks": ["posthog", "generic_api"], "DEFAULT_FLUSH_INTERVAL_SECONDS": 1}
        )
        path: Final = tmp_path / "posthog.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy(
                gateway,
                tmp_path,
                {
                    "POSTHOG_API_KEY": "phc_synthetic",
                    "POSTHOG_API_URL": posthog.url,
                    "GENERIC_LOGGER_ENDPOINT": generic.url,
                },
                config=path,
            ) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(api_base=provider.url + "/v1")
            user: Final = scenario.user(max_budget=USER_MAX_BUDGET)
            key: Final = scenario.key(models=[model], user_id=user)
            response: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "hi"}], "metadata": {"run_marker": marker}},
                key=key,
            )
            assert response.status_code == 200, response.text

            def posthog_events() -> tuple[dict, ...]:
                posthog_batches.extend(posthog.drain())
                return tuple(
                    event
                    for batch in posthog_batches
                    for event in json.loads(batch.body)["batch"]
                    if event["properties"].get("run_marker") == marker
                )

            def generic_events() -> tuple[dict, ...]:
                generic_batches.extend(generic.drain())
                return tuple(
                    event
                    for batch in generic_batches
                    for event in json.loads(batch.body)
                    if event["litellm_call_id"] == response.headers["x-litellm-call-id"]
                )

            (posthog_event,) = eventually(posthog_events, lambda values: len(values) == 1, seconds=15)
            (generic_event,) = eventually(generic_events, lambda values: len(values) == 1, seconds=15)

    assert generic_event["metadata"]["user_api_key_user_max_budget"] == USER_MAX_BUDGET
    properties: Final = posthog_event["properties"]
    assert {field: properties[field] for field in SPEND_AND_BUDGET_FIELDS if field in properties} == {}
