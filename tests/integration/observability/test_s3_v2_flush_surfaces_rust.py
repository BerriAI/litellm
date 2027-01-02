import json
import os
import re
import uuid
from collections.abc import Mapping
from itertools import product
from pathlib import Path
from typing import Final

import pytest
from _s3_v2_support import (
    BUCKET,
    PREFIX,
    SURFACES,
    RecordingS3Sink,
    call_surface,
    collect_payloads,
    matched_ids,
    mixed_burst,
    s3_config,
    surface_reply,
)
from integration._support.client import Gateway, eventually, held, object_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from integration.caching.response_cache_case import entry_keys, redis_store


pytestmark: Final = pytest.mark.shares_worker_state

PER_REQUEST_KEY: Final = re.compile(rf"^/{BUCKET}/{PREFIX}/\d{{4}}-\d{{2}}-\d{{2}}/.+\.json$")
BATCH_KEY: Final = re.compile(
    rf"^/{BUCKET}/{PREFIX}/\d{{4}}-\d{{2}}-\d{{2}}/batch_\d{{2}}-\d{{2}}-\d{{2}}_[0-9a-f]{{32}}\.jsonl$"
)


def test_s3_v2_mixed_surface_burst_bounds_puts_one_object_per_response_id(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "s3mix" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink()
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            answered: Final = mixed_burst(candidate, openai_model, anthropic_model, key, marker)
            payloads: Final = collect_payloads(sink, len(answered))
            targets: Final = tuple(sink.objects())
    assert sum(1 for r in provider.drain() if r.method == "POST") == 48
    assert sink.peak <= 16, f"peak concurrent PUTs {sink.peak} exceeded the default bound"
    assert all(PER_REQUEST_KEY.match(target) for target in targets), list(targets)
    assert len(targets) == 48
    assert matched_ids(payloads, answered)


def test_s3_v2_objects_name_the_litellm_version_that_wrote_them(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "s3ver" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink(delay_seconds=0.1)
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            running_version: Final = object_value(candidate.get("/health/readiness/details"))["litellm_version"]
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            unreachable_model: Final = scenario.model(
                api_base="http://127.0.0.1:1/v1", api_key="synthetic-provider-key", num_retries=0
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model, unreachable_model])
            for surface in SURFACES:
                call_surface(candidate, surface, openai_model, anthropic_model, key, f"{marker}-{surface}")
            failed: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": unreachable_model, "messages": [{"role": "user", "content": f"{marker}-failure"}]},
                key=key,
            )
            payloads: Final = collect_payloads(sink, len(SURFACES) + 1)
    assert failed.status_code >= 500, failed.text
    assert sorted(str(payload["status"]) for payload in payloads) == ["failure", *["success"] * len(SURFACES)]
    assert [payload.get("litellm_version") for payload in payloads] == [running_version] * len(payloads)


def test_s3_v2_mixed_surface_batch_writes_ndjson_lines_per_response_id(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "s3mixb" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink()
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {"s3_batch_file_upload": True})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            answered: Final = mixed_burst(candidate, openai_model, anthropic_model, key, marker)
            payloads: Final = collect_payloads(sink, len(answered))
            targets: Final = tuple(sink.objects())
            puts: Final = bucket.drain()
    assert sum(1 for r in provider.drain() if r.method == "POST") == 48
    assert all(BATCH_KEY.match(target) for target in targets), list(targets)
    assert all(put.headers["content-type"] == "application/x-ndjson" for put in puts), [put.headers for put in puts]
    assert matched_ids(payloads, answered)
    assert len(payloads) == 48


def test_s3_v2_sink_outage_mid_mixed_burst_recovers_every_response_id(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "s3mixo" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink(fail_attempts=30, fail_status=503, delay_seconds=0.2)
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            answered: Final = mixed_burst(candidate, openai_model, anthropic_model, key, marker)
            payloads: Final = collect_payloads(sink, len(answered), seconds=90)
    assert sum(1 for r in provider.drain() if r.method == "POST") == 48
    assert matched_ids(payloads, answered)
    assert len(payloads) == 48, "a stored id was overwritten or duplicated"


def test_s3_v2_cache_hit_twins_log_one_object_per_request(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "s3cache" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink(delay_seconds=0.1)
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            warmed: Final = tuple(
                call_surface(candidate, surface, openai_model, anthropic_model, key, f"{marker}-{surface}")
                for surface in SURFACES
            )
            with redis_store() as cache:
                eventually(
                    lambda: frozenset(entry_keys(cache, marker)), lambda owned: len(owned) >= len(SURFACES), seconds=30
                )
            repeated: Final = tuple(
                call_surface(candidate, surface, openai_model, anthropic_model, key, f"{marker}-{surface}", False)
                for surface in SURFACES
            )
            payloads: Final = collect_payloads(sink, 2 * len(SURFACES))
    assert sum(1 for r in provider.drain() if r.method == "POST") == len(SURFACES), (
        "a repeated request reached the upstream; the six repeats must all be served from cache"
    )
    assert len(payloads) == 12
    assert sum(1 for payload in payloads if payload["cache_hit"] is True) == 6
    assert sum(1 for payload in payloads if payload["cache_hit"] is not True) == 6
    assert matched_ids(payloads, warmed + repeated)


DISABLED_BY_UI_NAME: Final = {"litellm_disabled_callbacks": ["s3"]}
ANTHROPIC_MODEL: Final = "anthropic/claude-sonnet-4-5-20250929"


def _surface_or_rejection(request: Request) -> Reply:
    body: Final = json.loads(request.body) if request.method == "POST" and request.body else {}
    messages: Final = body.get("messages")
    prompt: Final = str(messages[0]["content"]) if isinstance(messages, list) and messages else ""
    if prompt.endswith("-fail"):
        return Reply(status=401, body=b'{"error": {"message": "synthetic upstream rejection", "code": "401"}}')
    return surface_reply(request)


def _landed(sink: RecordingS3Sink, needles: Mapping[str, tuple[str, ...]]) -> list[str]:
    stored: Final = "\n".join(json.dumps(payload) for payload in sink.payloads())
    return sorted(label for label, wanted in needles.items() if any(needle in stored for needle in wanted))


def test_s3_v2_skips_a_key_or_header_that_disables_s3_by_the_ui_name(gateway: Gateway, tmp_path: Path) -> None:
    assert os.environ.get("LITELLM_LICENSE"), (
        "LITELLM_LICENSE must be set: disabling callbacks is an enterprise feature"
    )
    marker: Final = "s3off" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink(delay_seconds=0.1)
    with wire_server(_surface_or_rejection) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model=ANTHROPIC_MODEL, api_base=provider.url, api_key="synthetic-provider-key"
            )
            models: Final = [openai_model, anthropic_model]
            control: Final = scenario.key(models=models)
            callers: Final[Mapping[str, tuple[str, Mapping[str, str]]]] = {
                "ui": (scenario.key(models=models, metadata=DISABLED_BY_UI_NAME), {}),
                "v2": (scenario.key(models=models, metadata={"litellm_disabled_callbacks": ["s3_v2"]}), {}),
                "hdr": (control, {"x-litellm-disable-callbacks": "s3"}),
                "ctl": (control, {}),
            }
            answered: Final = tuple(
                call_surface(
                    candidate,
                    surface,
                    openai_model,
                    anthropic_model,
                    callers[who][0],
                    f"{marker}-{surface}-{who}",
                    extra_headers=callers[who][1],
                )
                for surface, who in product(SURFACES, callers)
            )
            rejected: Final = {
                who: candidate.request(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": openai_model,
                        "messages": [{"role": "user", "content": f"{marker}-{who}-fail"}],
                        "cache": {"no-cache": True},
                    },
                    key=key,
                    headers=headers,
                )
                for who, (key, headers) in callers.items()
            }
            labels: Final = tuple(f"{marker}-{surface}-{who}" for surface, who in product(SURFACES, callers))
            needles: Final = {
                **{label: (label,) for label in labels},
                **{
                    f"{marker}-{who}-fail": (f"{marker}-{who}-fail", rejected[who].headers["x-litellm-call-id"])
                    for who in callers
                },
            }
            expected: Final = sorted(label for label in needles if label.endswith(("-ctl", "-ctl-fail")))
            logged: Final = held(
                lambda: _landed(sink, needles), lambda labels: labels == expected, holding=5, seconds=60
            )
    assert len(answered) == len(SURFACES) * len(callers)
    assert all(response.status_code == 401 for response in rejected.values()), [r.text for r in rejected.values()]
    assert logged == expected


def test_s3_v2_logs_page_has_no_cold_storage_body_for_a_key_that_disables_s3_by_the_ui_name(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), (
        "LITELLM_LICENSE must be set: disabling callbacks is an enterprise feature"
    )
    marker: Final = "s3cold" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink(delay_seconds=0.05)
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {}, {"cold_storage_custom_logger": "s3_v2"})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            disabled: Final = scenario.key(models=[model], metadata=DISABLED_BY_UI_NAME)
            control: Final = scenario.key(models=[model])
            prompts: Final = (f"{marker}-disabled", f"{marker}-control")
            call_surface(candidate, "chat", model, model, disabled, prompts[0])
            call_surface(candidate, "chat", model, model, control, prompts[1])
            stored: Final = held(
                lambda: _landed(sink, {prompt: (prompt,) for prompt in prompts}),
                lambda labels: labels == [prompts[1]],
                holding=5,
                seconds=30,
            )
            rows: Final = {
                prompt: eventually(
                    lambda prompt=prompt: candidate.rows(
                        'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (prompt,)
                    ),
                    lambda values: len(values) == 1,
                    seconds=60,
                )
                for prompt in prompts
            }
            pages: Final = {
                prompt: object_value(candidate.request("GET", f"/spend/logs/ui/{prompt}").json()) for prompt in prompts
            }
    assert stored == [prompts[1]]
    assert all(len(found) == 1 for found in rows.values()), rows
    assert pages[prompts[1]]["messages"] == [{"role": "user", "content": prompts[1]}], pages[prompts[1]]
    assert prompts[1] in json.dumps(pages[prompts[1]]["response"]), pages[prompts[1]]
    assert prompts[0] not in json.dumps(pages[prompts[0]]["messages"]), pages[prompts[0]]
    assert prompts[0] not in json.dumps(pages[prompts[0]]["response"]), pages[prompts[0]]


def test_s3_v2_skips_a_refused_request_from_a_key_that_disables_s3_by_the_ui_name(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), (
        "LITELLM_LICENSE must be set: disabling callbacks is an enterprise feature"
    )
    marker: Final = "s3refused" + uuid.uuid4().hex[:8]
    sink: Final = RecordingS3Sink(delay_seconds=0.05)
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as bucket:
        config: Final = s3_config(tmp_path, bucket.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            callers: Final = {
                "ui": scenario.key(models=[model], metadata=DISABLED_BY_UI_NAME),
                "ctl": scenario.key(models=[model]),
            }
            ghost: Final = f"ghost-{uuid.uuid4().hex}"
            refused: Final = {
                who: candidate.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": ghost, "messages": [{"role": "user", "content": f"{marker}-{who}-refused"}]},
                    key=key,
                )
                for who, key in callers.items()
            }
            needles: Final = {
                who: tuple(filter(None, (f"{marker}-{who}-refused", response.headers.get("x-litellm-call-id"))))
                for who, response in refused.items()
            }
            logged: Final = held(
                lambda: _landed(sink, needles), lambda labels: labels == ["ctl"], holding=5, seconds=60
            )
    assert all(
        response.status_code == 403 and "key_model_access_denied" in response.text for response in refused.values()
    ), [response.text for response in refused.values()]
    assert logged == ["ctl"]
