from __future__ import annotations

import base64
import hashlib
import itertools
import json
import os
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from integration._support.budget import case_timeout_seconds
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows, write_rows
from integration._support.wire import Reply, Request
from integration.security.test_hide_secrets_tool_compatibility import _peer
from integration.security.test_hide_secrets_tool_traffic import SECRET, TEXT, Rig, tool_rig
from pydantic import JsonValue

OPAQUE_ID: Final = base64.b64encode(hashlib.sha256(b"opaque-id").digest() * 2).decode().rstrip("=")


@pytest.mark.parametrize(
    ("detect_secrets_config", "opaque_id_kept"),
    (
        (None, False),
        ({"plugins_removed": [{"name": "Base64HighEntropyString"}]}, True),
    ),
    ids=("bundled-defaults", "plugins-removed"),
)
def test_plugins_removed_drops_only_the_named_detector(
    tmp_path: Path, detect_secrets_config: JsonValue, opaque_id_kept: bool
) -> None:
    def configure(configuration: dict[str, JsonValue]) -> None:  # mutable-ok: harness hooks edit the config in place
        guardrails: Final = configuration["guardrails"]
        assert isinstance(guardrails, list) and isinstance(guardrails[0], dict)
        params: Final = guardrails[0]["litellm_params"]
        assert isinstance(params, dict)
        params["detect_secrets_config"] = detect_secrets_config

    with tool_rig(tmp_path, configure=configure) as rig:
        rig.wire.drain()
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "gpt",
                "cache": {"no-cache": True},
                "messages": [{"role": "user", "content": f'{TEXT}\n{{"ref": "{OPAQUE_ID}"}}'}],
            },
        )
        assert response.status_code == 200, response.text
        sent: Final = rig.wire.drain()
        assert len(sent) == 1
        content: Final = json.loads(sent[0].body)["messages"][0]["content"]
        assert SECRET not in content and "[REDACTED]" in content, content
        assert (OPAQUE_ID in content) is opaque_id_kept, content


def _low_entropy(seed: bytes, length: int) -> str:
    return "".join("ghjkm"[byte % 5] for byte in hashlib.sha256(seed).digest() * 2)[:length]


BEAMER_TOKEN: Final = "b_" + _low_entropy(b"beamer", 44)
BITTREX_KEY: Final = _low_entropy(b"bittrex", 32)
TOKENS: Final = {"aws": SECRET, "opaque": OPAQUE_ID, "beamer": BEAMER_TOKEN, "bittrex": BITTREX_KEY}
DETECTED_AS: Final = {
    "aws": "AWS Access Key",
    "opaque": "Base64 High Entropy String",
    "beamer": "Beamer API token",
    "bittrex": "Bittrex Secrets",
}
CONTENT: Final = "\n".join((TEXT, f'{{"ref": "{OPAQUE_ID}"}}', f"beamer = {BEAMER_TOKEN}", f"bittrex = {BITTREX_KEY}"))
ENDPOINTS: Final = ("chat", "messages", "responses")
NO_BASE64: Final[JsonValue] = {"plugins_removed": [{"name": "Base64HighEntropyString"}]}


@dataclass(frozen=True, slots=True)
class Variant:
    guardrail: str
    config: JsonValue
    kept: frozenset[str]


VARIANTS: Final = {
    "defaults": Variant("hs-defaults", None, frozenset()),
    "plugins-removed": Variant("hs-no-base64", NO_BASE64, frozenset({"opaque"})),
    "plugins-used-and-removed": Variant(
        "hs-aws-and-base64",
        {
            "plugins_used": [{"name": "AWSKeyDetector"}, {"name": "Base64HighEntropyString", "limit": 4.5}],
            "plugins_removed": [{"name": "Base64HighEntropyString"}],
        },
        frozenset({"opaque", "beamer", "bittrex"}),
    ),
    "filters-used-only": Variant(
        "hs-filters-only",
        {"filters_used": [{"path": "detect_secrets.filters.regex.should_exclude_secret", "pattern": ["^b_"]}]},
        frozenset({"beamer"}),
    ),
    "unknown-name": Variant(
        "hs-unknown-name", {"plugins_removed": [{"name": "Base64HighEntropyStrings"}]}, frozenset()
    ),
    "malformed-plain-names": Variant("hs-malformed", {"plugins_removed": ["Base64HighEntropyString"]}, frozenset()),
    "malformed-string-beside-plugins-used": Variant(
        "hs-malformed-string",
        {"plugins_used": [{"name": "AWSKeyDetector"}], "plugins_removed": "AWSKeyDetector"},
        frozenset({"opaque", "beamer", "bittrex"}),
    ),
    "malformed-null-beside-plugins-used": Variant(
        "hs-malformed-null",
        {"plugins_used": [{"name": "AWSKeyDetector"}], "plugins_removed": None},
        frozenset({"opaque", "beamer", "bittrex"}),
    ),
}
MALFORMED: Final = tuple(name for name in VARIANTS if name.startswith("malformed-"))
MALFORMED_WARNING: Final = "plugins_removed is not a list of {name: <detector>} entries, so it is ignored"
AWS_ONLY: Final = Variant(
    "hs-aws-only", {"plugins_used": [{"name": "AWSKeyDetector"}]}, frozenset({"opaque", "beamer", "bittrex"})
)
NO_BEAMER: Final = Variant(
    "hs-no-beamer", {"plugins_removed": [{"name": "BeamerApiTokenDetector"}]}, frozenset({"beamer"})
)
NO_BITTREX: Final = Variant("hs-no-bittrex", {"plugins_removed": [{"name": "BittrexDetector"}]}, frozenset({"bittrex"}))


@dataclass(frozen=True, slots=True)
class Selection:
    guardrails: tuple[Variant, ...]
    kept: frozenset[str]


SELECTIONS: Final = {
    "aws-only-then-defaults": Selection((AWS_ONLY, VARIANTS["defaults"]), frozenset()),
    "no-beamer": Selection((NO_BEAMER,), NO_BEAMER.kept),
    "no-bittrex": Selection((NO_BITTREX,), NO_BITTREX.kept),
}


@dataclass(frozen=True, slots=True)
class Call:
    endpoint: str
    guardrails: tuple[str, ...]
    stream: bool = False
    marker: str = ""
    extra: str = ""


def _marker() -> str:
    return f"case_{uuid.uuid4().hex}"


SHAPES: Final = (("chat", False), ("chat", True), ("messages", False), ("messages", True), ("responses", False))


def _default_on_calls(count: int) -> tuple[Call, ...]:
    return tuple(
        Call(SHAPES[index % len(SHAPES)][0], (), SHAPES[index % len(SHAPES)][1], _marker()) for index in range(count)
    )


def _guardrail(variant: Variant, *, default_on: bool = False, mode: str = "pre_call") -> JsonValue:
    detection: Final[Mapping[str, JsonValue]] = (
        {} if variant.config is None else {"detect_secrets_config": variant.config}
    )
    return {
        "guardrail_name": variant.guardrail,
        "litellm_params": {"guardrail": "hide-secrets", "mode": mode, "default_on": default_on, **detection},
    }


def _configure(
    guardrails: Sequence[JsonValue], general: Mapping[str, JsonValue] | None = None, callbacks: Sequence[str] = ()
) -> Callable[[dict[str, JsonValue]], None]:  # mutable-ok: harness hooks edit the config in place
    def configure(configuration: dict[str, JsonValue]) -> None:  # mutable-ok: harness hooks edit the config in place
        settings: Final = configuration["general_settings"]
        router: Final = configuration["router_settings"]
        callback_settings: Final = configuration["litellm_settings"]
        assert isinstance(settings, dict) and isinstance(router, dict) and isinstance(callback_settings, dict)
        configuration["guardrails"] = list(guardrails)  # rebind-ok: harness hooks edit the config in place
        settings.update(general or {})
        router["disable_cooldowns"] = True
        callback_settings.update({"callbacks": list(callbacks)} if callbacks else {})

    return configure


def _arguments() -> JsonValue:
    return {"env": TEXT, "ref": OPAQUE_ID, "beamer": BEAMER_TOKEN, "bittrex": BITTREX_KEY}


def _request(call: Call) -> tuple[str, Mapping[str, JsonValue]]:
    text: Final = f"{call.marker} check these values\n{CONTENT}" + (f"\n{call.extra}" if call.extra else "")
    common: Final[Mapping[str, JsonValue]] = {
        "cache": {"no-cache": True},
        **({"guardrails": list(call.guardrails)} if call.guardrails else {}),
    }
    if call.endpoint == "chat":
        return "/v1/chat/completions", {
            **common,
            "model": "gpt",
            "stream": call.stream,
            "messages": [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_env", "arguments": json.dumps(_arguments())},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": CONTENT},
            ],
        }
    if call.endpoint == "messages":
        return "/v1/messages", {
            **common,
            "model": "claude",
            "max_tokens": 32,
            "stream": call.stream,
            "messages": [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tool_1", "name": "read_env", "input": _arguments()}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool_1", "content": CONTENT}]},
            ],
        }
    return "/v1/responses", {
        **common,
        "model": "gpt",
        "input": [
            {"role": "user", "content": text},
            {"type": "function_call", "call_id": "call_1", "name": "read_env", "arguments": json.dumps(_arguments())},
            {"type": "function_call_output", "call_id": "call_1", "output": CONTENT},
        ],
    }


def _send(proxy: Gateway, call: Call) -> httpx.Response:
    path, body = _request(call)
    with httpx.Client(base_url=proxy.client.base_url, timeout=case_timeout_seconds(), trust_env=False) as client:
        return Gateway(client, proxy.key, proxy.upstream_url).request(
            "POST", path, body, headers={"x-litellm-call-id": call.marker}
        )


def _burst(proxy: Gateway, calls: Sequence[Call]) -> tuple[httpx.Response, ...]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return tuple(pool.map(lambda call: _send(proxy, call), calls))


def _attempts(captured: Sequence[Request], marker: str) -> tuple[Mapping[str, JsonValue], ...]:
    return tuple(json.loads(request.body) for request in captured if marker.encode() in request.body)


def _placements(endpoint: str, sent: Mapping[str, JsonValue]) -> Mapping[str, str]:
    items: Final = sent["input"] if endpoint == "responses" else sent["messages"]
    assert isinstance(items, list) and len(items) == 3, sent
    return {"user text": json.dumps(items[0]), "tool call": json.dumps(items[1]), "tool result": json.dumps(items[2])}


def _assert_kept(endpoint: str, sent: Mapping[str, JsonValue], kept: frozenset[str]) -> None:
    for placement, text in _placements(endpoint, sent).items():
        reached: Final = frozenset(name for name, value in TOKENS.items() if value in text)
        assert reached == kept, (placement, sorted(reached), sorted(kept), text)
        assert kept == frozenset(TOKENS) or "[REDACTED]" in text, (placement, text)


def _spend_row(rig: Rig, call_id: str) -> Mapping[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT status, metadata FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s OR request_id=%s',
            (call_id, call_id),
            database_url=rig.database_url,
        ),
        lambda observed: len(observed) == 1,
        seconds=70,
    )
    return rows[0]


def _guardrail_runs(row: Mapping[str, JsonValue]) -> Mapping[str, Mapping[str, JsonValue]]:
    metadata: Final = row["metadata"]
    assert isinstance(metadata, dict), row
    information: Final = metadata.get("guardrail_information") or []
    assert isinstance(information, list), row
    return {
        str(entry.get("guardrail_name")): entry
        for entry in information
        if isinstance(entry, dict) and entry.get("guardrail_status") is not None
    }


def _assert_masked(run: Mapping[str, JsonValue], kept: frozenset[str]) -> None:
    assert run.get("guardrail_status") == "success", run
    counts: Final = run.get("masked_entity_count") or {}
    assert isinstance(counts, dict), run
    redacted: Final = frozenset(DETECTED_AS[name] for name in TOKENS if name not in kept)
    assert redacted <= counts.keys(), (sorted(counts), sorted(redacted))
    assert not counts.keys() & {DETECTED_AS[name] for name in kept}, (sorted(counts), sorted(kept))


def _log_lines(rig: Rig, needle: str) -> tuple[str, ...]:
    return tuple(line for line in rig.owned.log.read_text().splitlines() if needle in line)


@pytest.fixture(scope="module")
def matrix(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    guardrails: Final = tuple(_guardrail(variant) for variant in VARIANTS.values())
    with tool_rig(
        tmp_path_factory.mktemp("hide-secrets-plugins-matrix"), _peer, configure=_configure(guardrails)
    ) as rig:
        yield rig


MATRIX_CELLS: Final = tuple(
    (variant, endpoint, stream) for variant, (endpoint, stream) in itertools.product(VARIANTS, SHAPES)
)


@pytest.mark.parametrize(
    ("variant", "endpoint", "stream"),
    MATRIX_CELLS,
    ids=[f"{variant}-{endpoint}-{'stream' if stream else 'json'}" for variant, endpoint, stream in MATRIX_CELLS],
)
def test_detector_list_decides_which_values_reach_the_provider(
    matrix: Rig, variant: str, endpoint: str, stream: bool
) -> None:
    case: Final = VARIANTS[variant]
    call: Final = Call(endpoint, (case.guardrail,), stream, _marker())
    matrix.wire.drain()
    response: Final = _send(matrix.proxy, call)
    assert response.status_code == 200 and "accepted" in response.text, response.text
    attempts: Final = _attempts(matrix.wire.drain(), call.marker)
    assert len(attempts) == 1, attempts
    _assert_kept(endpoint, attempts[0], case.kept)
    _assert_masked(_guardrail_runs(_spend_row(matrix, call.marker))[case.guardrail], case.kept)


def test_unknown_detector_name_warns_once_per_worker_at_load(matrix: Rig) -> None:
    warning: Final = "plugins_removed names no detector in plugins_used: ['Base64HighEntropyStrings']"
    at_load: Final = eventually(
        lambda: _log_lines(matrix, "plugins_removed names no detector"),
        lambda lines: len(lines) == len(matrix.owned.worker_pids()),
        seconds=30,
    )
    assert all(warning in line for line in at_load), at_load
    for endpoint in ENDPOINTS:
        response = _send(matrix.proxy, Call(endpoint, (VARIANTS["unknown-name"].guardrail,), marker=_marker()))
        assert response.status_code == 200, response.text
    assert _log_lines(matrix, "plugins_removed names no detector") == at_load


def test_malformed_plugins_removed_is_ignored_with_a_warning_at_load(matrix: Rig) -> None:
    at_load: Final = eventually(
        lambda: _log_lines(matrix, MALFORMED_WARNING),
        lambda lines: len(lines) == len(MALFORMED) * len(matrix.owned.worker_pids()),
        seconds=30,
    )
    skipped: Final = _log_lines(matrix, "Skipping guardrail")
    assert not skipped, skipped
    for name in MALFORMED:
        response = _send(matrix.proxy, Call("chat", (VARIANTS[name].guardrail,), marker=_marker()))
        assert response.status_code == 200, (name, response.text)
    assert _log_lines(matrix, MALFORMED_WARNING) == at_load


@pytest.mark.parametrize("opening", ("aws-only-then-defaults", "no-beamer"))
def test_guardrails_with_different_detector_lists_share_a_worker(tmp_path: Path, opening: str) -> None:
    guardrails: Final = tuple(
        _guardrail(variant) for variant in (AWS_ONLY, VARIANTS["defaults"], NO_BEAMER, NO_BITTREX)
    )
    opening_calls: Final = tuple(
        (
            opening,
            Call("chat", tuple(variant.guardrail for variant in SELECTIONS[opening].guardrails), marker=_marker()),
        )
        for _ in range(8)
    )
    names: Final = tuple(SELECTIONS)
    mixed_calls: Final = tuple(
        (
            names[index % len(names)],
            Call(
                ENDPOINTS[index // len(names) % len(ENDPOINTS)],
                tuple(variant.guardrail for variant in SELECTIONS[names[index % len(names)]].guardrails),
                marker=_marker(),
            ),
        )
        for index in range(27)
    )
    with tool_rig(tmp_path, _peer, configure=_configure(guardrails)) as rig:
        for wave in (opening_calls, mixed_calls):
            rig.wire.drain()
            responses = _burst(rig.proxy, tuple(call for _, call in wave))
            captured = rig.wire.drain()
            for (selection, call), response in zip(wave, responses):
                assert response.status_code == 200 and "accepted" in response.text, (selection, response.text)
                attempts = _attempts(captured, call.marker)
                assert len(attempts) == 1, (selection, attempts)
                _assert_kept(call.endpoint, attempts[0], SELECTIONS[selection].kept)
        for selection, call in (*opening_calls, *mixed_calls):
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert all(
                runs[variant.guardrail]["guardrail_status"] == "success" for variant in SELECTIONS[selection].guardrails
            ), (selection, runs)


AWS_BASE: Final = "from detect_secrets.plugins.aws import AWSKeyDetector as Base"
CREDENTIAL_KEYWORD_BASE: Final = "from litellm_enterprise.enterprise_callbacks.secrets_plugins.credential_keyword import CredentialKeywordDetector as Base"
PASSWORD_LINE: Final = "password=" + hashlib.sha256(b"password").hexdigest()[:20]


def _custom_detector(directory: Path, base_import: str, kept: frozenset[str]) -> Variant:
    plugin: Final = directory / "custom_detector.py"
    plugin.write_text(f"{base_import}\n\n\nclass CustomDetector(Base):\n    pass\n")
    return Variant("hs-custom", {"plugins_used": [{"name": "CustomDetector", "path": f"file://{plugin}"}]}, kept)


def _masked_types(runs: Mapping[str, Mapping[str, JsonValue]], guardrail: str) -> frozenset[str]:
    run: Final = runs[guardrail]
    assert run.get("guardrail_status") == "success", (guardrail, runs)
    counts: Final = run.get("masked_entity_count") or {}
    assert isinstance(counts, dict), run
    return frozenset(counts)


@pytest.mark.parametrize("first", ("custom", "defaults"))
def test_guardrails_whose_plugins_share_a_detection_type_redact_in_either_order(tmp_path: Path, first: str) -> None:
    defaults: Final = VARIANTS["defaults"]
    custom: Final = _custom_detector(tmp_path, AWS_BASE, frozenset({"opaque", "beamer", "bittrex"}))
    leading, trailing = (custom, defaults) if first == "custom" else (defaults, custom)
    configure: Final = _configure((_guardrail(leading, default_on=True), _guardrail(trailing)))
    calls: Final = tuple(
        Call(endpoint, guardrails, stream, _marker())
        for _, (endpoint, stream), guardrails in itertools.product(range(3), SHAPES, ((), (trailing.guardrail,)))
    )
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        responses: Final = _burst(rig.proxy, calls)
        captured: Final = rig.wire.drain()
        for call, response in zip(calls, responses):
            assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
            attempts = _attempts(captured, call.marker)
            assert len(attempts) == 1, (call, attempts)
            _assert_kept(call.endpoint, attempts[0], frozenset() if call.guardrails else leading.kept)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert DETECTED_AS["aws"] in _masked_types(runs, leading.guardrail), (call, runs)
            if call.guardrails:
                masked = _masked_types(runs, trailing.guardrail) | _masked_types(runs, leading.guardrail)
                assert masked >= {DETECTED_AS[name] for name in TOKENS}, (call, runs)


def test_custom_plugin_sharing_a_bundled_detection_type_redacts_between_trimmed_and_default_guardrails(
    tmp_path: Path,
) -> None:
    defaults: Final = VARIANTS["defaults"]
    custom: Final = _custom_detector(tmp_path, CREDENTIAL_KEYWORD_BASE, frozenset(TOKENS))
    order: Final = (AWS_ONLY, custom, defaults)
    configure: Final = _configure(tuple(_guardrail(variant, default_on=True) for variant in order))
    calls: Final = tuple(
        Call(endpoint, (), stream, _marker(), PASSWORD_LINE)
        for _, (endpoint, stream) in itertools.product(range(2), SHAPES)
    )
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        responses: Final = _burst(rig.proxy, calls)
        captured: Final = rig.wire.drain()
        for call, response in zip(calls, responses):
            assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
            attempts = _attempts(captured, call.marker)
            assert len(attempts) == 1, (call, attempts)
            _assert_kept(call.endpoint, attempts[0], frozenset())
            assert PASSWORD_LINE not in json.dumps(attempts[0]), attempts[0]
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert DETECTED_AS["aws"] in _masked_types(runs, AWS_ONLY.guardrail), (call, runs)
            assert "Credential Keyword" in _masked_types(runs, custom.guardrail), (call, runs)
            assert _masked_types(runs, defaults.guardrail) >= {
                DETECTED_AS[name] for name in ("opaque", "beamer", "bittrex")
            }, (call, runs)


SLACK_BASE: Final = "from detect_secrets.plugins.slack import SlackDetector as Base"
SLACK_DIGEST: Final = hashlib.sha256(b"slack").hexdigest()
SHORT_SLACK_TOKEN: Final = "-".join(
    ("xox" + "p", str(int(SLACK_DIGEST[:5], 16)), str(int(SLACK_DIGEST[5:10], 16)), SLACK_DIGEST[10:30])
)


def test_custom_slack_plugin_leaves_the_default_guardrail_redacting_short_slack_tokens(tmp_path: Path) -> None:
    defaults: Final = VARIANTS["defaults"]
    custom: Final = _custom_detector(tmp_path, SLACK_BASE, frozenset(TOKENS))
    configure: Final = _configure((_guardrail(defaults, default_on=True), _guardrail(custom)))
    calls: Final = tuple(
        Call(endpoint, guardrails, stream, _marker(), f"slack {SHORT_SLACK_TOKEN}")
        for _, (endpoint, stream), guardrails in itertools.product(range(3), SHAPES, ((), (custom.guardrail,)))
    )
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        responses: Final = _burst(rig.proxy, calls)
        captured: Final = rig.wire.drain()
        for call, response in zip(calls, responses):
            assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
            attempts = _attempts(captured, call.marker)
            assert len(attempts) == 1, (call, attempts)
            _assert_kept(call.endpoint, attempts[0], frozenset())
            assert SHORT_SLACK_TOKEN not in json.dumps(attempts[0]), (call, attempts[0])
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert all(runs[name]["guardrail_status"] == "success" for name in call.guardrails), (call, runs)
            assert "Slack Token" in _masked_types(runs, defaults.guardrail), (call, runs)


TEAM_TOKENS: Final = {
    "Team A Token": "teama_" + hashlib.sha256(b"team-a").hexdigest()[:20],
    "Team B Token": "teamb_" + hashlib.sha256(b"team-b").hexdigest()[:20],
}


def _regex_detector(directory: Path, guardrail: str, secret_type: str) -> Variant:
    directory.mkdir()
    plugin: Final = directory / "custom_detector.py"
    prefix: Final = TEAM_TOKENS[secret_type].split("_")[0]
    plugin.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        f"class CustomDetector(RegexBasedDetector):\n    secret_type = {secret_type!r}\n"
        f"    denylist = (re.compile(r'{prefix}_[0-9a-f]{{20}}'),)\n"
    )
    return Variant(
        guardrail, {"plugins_used": [{"name": "CustomDetector", "path": f"file://{plugin}"}]}, frozenset(TOKENS)
    )


def test_guardrails_whose_plugin_files_share_a_class_name_each_use_their_own_detector(tmp_path: Path) -> None:
    defaults: Final = VARIANTS["defaults"]
    detects: Final = {
        "hs-team-a": "Team A Token",
        "hs-team-b": "Team B Token",
    }
    teams: Final = tuple(
        _regex_detector(tmp_path / f"plugin-{guardrail}", guardrail, kind) for guardrail, kind in detects.items()
    )
    configure: Final = _configure((_guardrail(defaults, default_on=True), *(_guardrail(team) for team in teams)))
    extra: Final = "\n".join(f"team {token}" for token in TEAM_TOKENS.values())
    calls: Final = tuple(
        Call(endpoint, (guardrail,), stream, _marker(), extra)
        for _, (endpoint, stream), guardrail in itertools.product(range(3), SHAPES, detects)
    )
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        responses: Final = _burst(rig.proxy, calls)
        captured: Final = rig.wire.drain()
        for call, response in zip(calls, responses):
            assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
            attempts = _attempts(captured, call.marker)
            assert len(attempts) == 1, (call, attempts)
            _assert_kept(call.endpoint, attempts[0], frozenset())
            sent = json.dumps(attempts[0])
            reached = frozenset(kind for kind, token in TEAM_TOKENS.items() if token in sent)
            assert reached == TEAM_TOKENS.keys() - {detects[call.guardrails[0]]}, (call, sent)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert _masked_types(runs, call.guardrails[0]) == {detects[call.guardrails[0]]}, (call, runs)


GITHUB_TOKEN: Final = "gh" + "p_" + hashlib.sha256(b"github").hexdigest()[:36]
GITHUB_DETECTED_AS: Final = "GitHub Token"
BUNDLED_PLUGINS: Final = (
    Path(os.environ.get("INTEGRATION_PROXY_ROOT") or Path(__file__).resolve().parents[3])
    / "litellm/enterprise/litellm_enterprise/enterprise_callbacks/secrets_plugins"
)
GITHUB_WITHOUT_PATH: Final = {
    "plugins-used": Variant(
        "hs-github",
        {"plugins_used": [{"name": "AWSKeyDetector"}, {"name": "GitHubTokenCustomDetector"}]},
        frozenset({"opaque", "beamer", "bittrex"}),
    ),
    "plugins-used-and-removed": Variant(
        "hs-github",
        {
            "plugins_used": [
                {"name": "AWSKeyDetector"},
                {"name": "GitHubTokenCustomDetector"},
                {"name": "Base64HighEntropyString", "limit": 4.5},
            ],
            "plugins_removed": [{"name": "Base64HighEntropyString"}],
        },
        frozenset({"opaque", "beamer", "bittrex"}),
    ),
    "beside-a-bundled-path-spelled-another-way": Variant(
        "hs-github",
        {
            "plugins_used": [
                {"name": "AWSKeyDetector"},
                {"name": "BeamerApiTokenDetector", "path": f"file://{BUNDLED_PLUGINS}/./beamer_api_token.py"},
                {"name": "GitHubTokenCustomDetector"},
            ]
        },
        frozenset({"opaque", "bittrex"}),
    ),
}


def _calls_carrying(guardrail: str, line: str) -> tuple[Call, ...]:
    return tuple(
        Call(endpoint, (guardrail,), stream, _marker(), line)
        for _, (endpoint, stream) in itertools.product(range(2), SHAPES)
    )


def _assert_withheld(rig: Rig, calls: Sequence[Call], kept: frozenset[str], token: str) -> None:
    responses: Final = _burst(rig.proxy, calls)
    captured: Final = rig.wire.drain()
    for call, response in zip(calls, responses):
        assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
        attempts = _attempts(captured, call.marker)
        assert len(attempts) == 1, (call, attempts)
        _assert_kept(call.endpoint, attempts[0], kept)
        assert token not in json.dumps(attempts[0]), (call, attempts[0])


@pytest.mark.parametrize("config", ("plugins-used", "beside-a-bundled-path-spelled-another-way"))
@pytest.mark.parametrize("first", ("legacy-callback", "default-guardrail"))
def test_bundled_detector_named_without_a_path_redacts_after_the_default_list_scans(
    tmp_path: Path, first: str, config: str
) -> None:
    github: Final = GITHUB_WITHOUT_PATH[config]
    defaults: Final = () if first == "legacy-callback" else (_guardrail(VARIANTS["defaults"], default_on=True),)
    callbacks: Final = ("hide_secrets",) if first == "legacy-callback" else ()
    calls: Final = _calls_carrying(github.guardrail, f"github {GITHUB_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((*defaults, _guardrail(github)), callbacks=callbacks)) as rig:
        rig.wire.drain()
        _assert_withheld(rig, calls, frozenset(), GITHUB_TOKEN)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert runs[github.guardrail]["guardrail_status"] == "success", (call, runs)


@pytest.mark.parametrize("config", tuple(GITHUB_WITHOUT_PATH))
def test_bundled_detector_named_without_a_path_redacts_when_it_scans_first(tmp_path: Path, config: str) -> None:
    github: Final = GITHUB_WITHOUT_PATH[config]
    calls: Final = _calls_carrying(github.guardrail, f"github {GITHUB_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(github),))) as rig:
        rig.wire.drain()
        _assert_withheld(rig, calls, github.kept, GITHUB_TOKEN)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            masked = {*(DETECTED_AS[kind] for kind in TOKENS if kind not in github.kept), GITHUB_DETECTED_AS}
            assert _masked_types(runs, github.guardrail) == masked, (call, runs)


def test_builtin_detector_name_shared_with_a_bundled_file_keeps_the_builtin_detector(tmp_path: Path) -> None:
    slack: Final = Variant(
        "hs-slack",
        {"plugins_used": [{"name": "AWSKeyDetector"}, {"name": "SlackDetector"}]},
        frozenset({"opaque", "beamer", "bittrex"}),
    )
    calls: Final = _calls_carrying(slack.guardrail, f"slack {SHORT_SLACK_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(slack),))) as rig:
        rig.wire.drain()
        _assert_withheld(rig, calls, slack.kept, SHORT_SLACK_TOKEN)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert _masked_types(runs, slack.guardrail) == {DETECTED_AS["aws"], "Slack Token"}, (call, runs)


SHARED_CLASS_TYPES: Final = {"openai-api-key": "Own OpenAI Key", "credential-keyword": "Credential Keyword"}
SHARED_CLASS_NAMES: Final = {
    "openai-api-key": "OpenAIApiKeyDetector",
    "credential-keyword": "CredentialKeywordDetector",
}
OWN_SHARED_TOKEN: Final = "ownshared_" + hashlib.sha256(b"own-shared").hexdigest()[:20]
OWN_TOKEN: Final = "owntok_" + hashlib.sha256(b"own-token").hexdigest()[:20]


@pytest.mark.parametrize("shared", tuple(SHARED_CLASS_NAMES))
def test_bundled_name_without_a_path_beside_an_own_file_defining_that_class_uses_the_own_class(
    tmp_path: Path, shared: str
) -> None:
    plugin: Final = tmp_path / "own.py"
    plugin.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        f"class {SHARED_CLASS_NAMES[shared]}(RegexBasedDetector):\n    secret_type = {SHARED_CLASS_TYPES[shared]!r}\n"
        "    denylist = (re.compile(r'ownshared_[0-9a-f]{20}'),)\n\n\n"
        "class OwnDetector(RegexBasedDetector):\n    secret_type = 'Own Token'\n"
        "    denylist = (re.compile(r'owntok_[0-9a-f]{20}'),)\n"
    )
    own: Final = Variant(
        "hs-own",
        {"plugins_used": [{"name": SHARED_CLASS_NAMES[shared]}, {"name": "OwnDetector", "path": f"file://{plugin}"}]},
        frozenset(TOKENS),
    )
    calls: Final = _calls_carrying(own.guardrail, f"own {OWN_SHARED_TOKEN}\nown {OWN_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(own, default_on=True),))) as rig:
        rig.wire.drain()
        responses: Final = _burst(rig.proxy, calls)
        captured: Final = rig.wire.drain()
        for call, response in zip(calls, responses):
            assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
            attempts = _attempts(captured, call.marker)
            assert len(attempts) == 1, (call, attempts)
            sent = json.dumps(attempts[0])
            assert OWN_SHARED_TOKEN not in sent and OWN_TOKEN not in sent, (call, sent)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert _masked_types(runs, own.guardrail) == {SHARED_CLASS_TYPES[shared], "Own Token"}, (call, runs)


def test_bundled_detector_named_without_a_path_redacts_once_the_own_plugin_file_is_removed(tmp_path: Path) -> None:
    plugin: Final = tmp_path / "own.py"
    plugin.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "class OwnDetector(RegexBasedDetector):\n    secret_type = 'Own Token'\n"
        "    denylist = (re.compile(r'owntok_[0-9a-f]{20}'),)\n"
    )
    github: Final = Variant(
        "hs-github-own-removed",
        {
            "plugins_used": [
                {"name": "OwnDetector", "path": f"file://{plugin}"},
                {"name": "GitHubTokenCustomDetector"},
            ],
            "plugins_removed": [{"name": "OwnDetector"}],
        },
        frozenset(TOKENS),
    )
    calls: Final = _calls_carrying(github.guardrail, f"github {GITHUB_TOKEN}\nown {OWN_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(github),))) as rig:
        rig.wire.drain()
        _assert_withheld(rig, calls, github.kept, GITHUB_TOKEN)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert _masked_types(runs, github.guardrail) == {GITHUB_DETECTED_AS}, (call, runs)


OPENAI_KEY: Final = "s" + "k-" + hashlib.sha256(b"openai").hexdigest()[:40]


@dataclass(frozen=True, slots=True)
class OwnPluginFile:
    file_name: str
    class_name: str
    source: Callable[[], str]
    token: str
    detected_as: str


OWN_PLUGIN_FILES: Final = {
    "own-class": OwnPluginFile(
        "own.py",
        "OwnDetector",
        lambda: (
            "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
            "class OwnDetector(RegexBasedDetector):\n    secret_type = 'Own Token'\n"
            "    denylist = (re.compile(r'owntok_[0-9a-f]{20}'),)\n"
        ),
        OWN_TOKEN,
        "Own Token",
    ),
    "bundled-openai-copy": OwnPluginFile(
        "openai_api_key.py",
        "OpenAIApiKeyDetector",
        lambda: (BUNDLED_PLUGINS / "openai_api_key.py").read_text(),
        OPENAI_KEY,
        "Strict OpenAI API Key",
    ),
}


def _assert_redacted(
    rig: Rig, calls: Sequence[Call], guardrail: str, tokens: Mapping[str, str], *, exact: bool
) -> None:
    responses: Final = _burst(rig.proxy, calls)
    captured: Final = rig.wire.drain()
    for call, response in zip(calls, responses):
        assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
        attempts = _attempts(captured, call.marker)
        assert len(attempts) == 1, (call, attempts)
        sent = json.dumps(attempts[0])
        assert not [kind for kind, token in tokens.items() if token in sent], (call, sent)
    for call in calls:
        masked = _masked_types(_guardrail_runs(_spend_row(rig, call.marker)), guardrail)
        assert masked <= tokens.keys(), (call, masked)
        assert not exact or masked == tokens.keys(), (call, masked)


@pytest.mark.parametrize("own", tuple(OWN_PLUGIN_FILES))
@pytest.mark.parametrize("first", ("legacy-callback", "default-guardrail", "fresh-worker"))
def test_bundled_detector_named_without_a_path_beside_an_own_plugin_file_redacts(
    tmp_path: Path, first: str, own: str
) -> None:
    spec: Final = OWN_PLUGIN_FILES[own]
    plugin: Final = tmp_path / spec.file_name
    plugin.write_text(spec.source())
    mixed: Final = Variant(
        "hs-github-own",
        {
            "plugins_used": [
                {"name": "GitHubTokenCustomDetector"},
                {"name": spec.class_name, "path": f"file://{plugin}"},
            ]
        },
        frozenset(TOKENS),
    )
    defaults: Final = (_guardrail(VARIANTS["defaults"], default_on=True),) if first == "default-guardrail" else ()
    callbacks: Final = ("hide_secrets",) if first == "legacy-callback" else ()
    calls: Final = _calls_carrying(mixed.guardrail, f"github {GITHUB_TOKEN}\nown {spec.token}")
    with tool_rig(tmp_path, _peer, configure=_configure((*defaults, _guardrail(mixed)), callbacks=callbacks)) as rig:
        rig.wire.drain()
        _assert_redacted(
            rig,
            calls,
            mixed.guardrail,
            {GITHUB_DETECTED_AS: GITHUB_TOKEN, spec.detected_as: spec.token},
            exact=first == "fresh-worker",
        )


@pytest.mark.parametrize("first", ("default-guardrail", "fresh-worker"))
def test_bundled_detector_named_with_a_missing_plugin_file_redacts_with_the_bundled_detector(
    tmp_path: Path, first: str
) -> None:
    missing: Final = Variant(
        "hs-github-missing-file",
        {
            "plugins_used": [
                {"name": "GitHubTokenCustomDetector", "path": f"file://{tmp_path / 'missing' / 'github_token.py'}"}
            ]
        },
        frozenset(TOKENS),
    )
    defaults: Final = (_guardrail(VARIANTS["defaults"], default_on=True),) if first == "default-guardrail" else ()
    calls: Final = _calls_carrying(missing.guardrail, f"github {GITHUB_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((*defaults, _guardrail(missing)))) as rig:
        rig.wire.drain()
        _assert_redacted(
            rig, calls, missing.guardrail, {GITHUB_DETECTED_AS: GITHUB_TOKEN}, exact=first == "fresh-worker"
        )


@pytest.mark.parametrize("first", ("default-guardrail", "fresh-worker"))
def test_bundled_detector_given_a_plugin_file_that_defines_another_selected_name_keeps_that_file_loaded(
    tmp_path: Path, first: str
) -> None:
    spec: Final = OWN_PLUGIN_FILES["bundled-openai-copy"]
    plugin: Final = tmp_path / spec.file_name
    plugin.write_text(spec.source())
    mislabeled: Final = Variant(
        "hs-github-mislabeled",
        {
            "plugins_used": [
                {"name": "GitHubTokenCustomDetector", "path": f"file://{plugin}"},
                {"name": spec.class_name},
            ]
        },
        frozenset(TOKENS),
    )
    defaults: Final = (_guardrail(VARIANTS["defaults"], default_on=True),) if first == "default-guardrail" else ()
    calls: Final = _calls_carrying(mislabeled.guardrail, f"github {GITHUB_TOKEN}\nown {spec.token}")
    with tool_rig(tmp_path, _peer, configure=_configure((*defaults, _guardrail(mislabeled)))) as rig:
        rig.wire.drain()
        _assert_redacted(
            rig,
            calls,
            mislabeled.guardrail,
            {GITHUB_DETECTED_AS: GITHUB_TOKEN, spec.detected_as: spec.token},
            exact=first == "fresh-worker",
        )


def test_bundled_detector_name_defined_inside_a_block_of_its_own_plugin_file_uses_that_file(tmp_path: Path) -> None:
    plugin: Final = tmp_path / "nested.py"
    plugin.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n"
        "if True:\n\n    class GitHubTokenCustomDetector(RegexBasedDetector):\n"
        "        secret_type = 'Own Token'\n        denylist = (re.compile(r'owntok_[0-9a-f]{20}'),)\n"
    )
    nested: Final = Variant(
        "hs-github-nested",
        {"plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{plugin}"}]},
        frozenset(TOKENS),
    )
    calls: Final = _calls_carrying(nested.guardrail, f"own {OWN_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(nested),))) as rig:
        rig.wire.drain()
        _assert_redacted(rig, calls, nested.guardrail, {"Own Token": OWN_TOKEN}, exact=True)


METERED_PLUGIN: Final = (
    "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\nfrom prometheus_client import Counter\n\n"
    "IMPORTS = Counter('hide_secrets_metered_plugin_imports', 'Imports of this hide-secrets plugin file')\n\n\n"
    "class MeteredDetector(RegexBasedDetector):\n    secret_type = 'Own Token'\n"
    "    denylist = (re.compile(r'owntok_[0-9a-f]{20}'),)\n"
)


def test_guardrails_sharing_an_own_plugin_file_that_registers_a_metric_both_redact(tmp_path: Path) -> None:
    plugin: Final = tmp_path / "metered.py"
    plugin.write_text(METERED_PLUGIN)
    metered: Final = {"name": "MeteredDetector", "path": f"file://{plugin}"}
    github: Final = {"name": "GitHubTokenCustomDetector", "path": f"file://{BUNDLED_PLUGINS / 'github_token.py'}"}
    github_and_metered: Final = Variant("hs-github-and-metered", {"plugins_used": [github, metered]}, frozenset(TOKENS))
    metered_only: Final = Variant("hs-metered", {"plugins_used": [metered]}, frozenset(TOKENS))
    calls: Final = _calls_carrying(metered_only.guardrail, f"github {GITHUB_TOKEN}\nown {OWN_TOKEN}")
    configure: Final = _configure((_guardrail(github_and_metered, default_on=True), _guardrail(metered_only)))
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        _assert_redacted(
            rig,
            calls,
            github_and_metered.guardrail,
            {GITHUB_DETECTED_AS: GITHUB_TOKEN, "Own Token": OWN_TOKEN},
            exact=True,
        )


@pytest.mark.parametrize("spelling", ("dot-segment", "symlink"))
def test_one_own_plugin_file_named_under_two_path_spellings_is_imported_once(tmp_path: Path, spelling: str) -> None:
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "metered.py").write_text(METERED_PLUGIN)
    (tmp_path / "plugins-link").symlink_to(plugins, target_is_directory=True)
    spelled_paths: Final = {
        "dot-segment": f"file://{plugins}/./metered.py",
        "symlink": f"file://{tmp_path}/plugins-link/metered.py",
    }
    metered: Final = Variant(
        "hs-metered",
        {"plugins_used": [{"name": "MeteredDetector", "path": f"file://{plugins}/metered.py"}]},
        frozenset(),
    )
    spelled: Final = Variant(
        "hs-metered-spelled",
        {"plugins_used": [{"name": "MeteredDetector", "path": spelled_paths[spelling]}]},
        frozenset(),
    )
    calls: Final = _calls_carrying(spelled.guardrail, f"own {OWN_TOKEN}")
    configure: Final = _configure((_guardrail(metered, default_on=True), _guardrail(spelled)))
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        _assert_redacted(rig, calls, metered.guardrail, {"Own Token": OWN_TOKEN}, exact=True)
        for call in calls:
            runs = _guardrail_runs(_spend_row(rig, call.marker))
            assert runs[spelled.guardrail]["guardrail_status"] == "success", (call, runs)
        applied: Final = rig.proxy.request(
            "POST", "/guardrails/apply_guardrail", {"guardrail_name": spelled.guardrail, "text": f"own {OWN_TOKEN}"}
        )
        assert applied.status_code == 200 and OWN_TOKEN not in applied.text, applied.text
        assert "[REDACTED]" in applied.text, applied.text


PLUGIN_HEADER: Final = "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"


def _detector_class(class_name: str, secret_type: str, prefix: str) -> str:
    return (
        f"class {class_name}(RegexBasedDetector):\n    secret_type = {secret_type!r}\n"
        f"    denylist = (re.compile(r'{prefix}_[0-9a-f]{{20}}'),)\n\n\n"
    )


SIBLING_ON_PATH: Final = "import sys\nfrom pathlib import Path\n\nsys.path.insert(0, str(Path(__file__).parent))\n\n"
BOUND_WITHOUT_A_CLASS_STATEMENT: Final = {
    "factory": PLUGIN_HEADER
    + "GitHubTokenCustomDetector = type(\n    'GitHubTokenCustomDetector',\n    (RegexBasedDetector,),\n"
    + "    {'secret_type': 'Own Token', 'denylist': (re.compile(r'owntok_[0-9a-f]{20}'),)},\n)\n",
    "assignment": SIBLING_ON_PATH
    + "import own_github_detectors\n\nGitHubTokenCustomDetector = own_github_detectors.GitHubTokenCustomDetector\n",
    "star-import": SIBLING_ON_PATH + "from own_github_detectors import *\n",
}


@pytest.mark.parametrize("binding", tuple(BOUND_WITHOUT_A_CLASS_STATEMENT))
def test_bundled_detector_name_bound_in_its_own_plugin_file_without_a_class_statement_uses_that_file(
    tmp_path: Path, binding: str
) -> None:
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "own_github_detectors.py").write_text(
        PLUGIN_HEADER + _detector_class("GitHubTokenCustomDetector", "Own Token", "owntok")
    )
    (plugins / "own_github.py").write_text(BOUND_WITHOUT_A_CLASS_STATEMENT[binding])
    bound: Final = Variant(
        "hs-github-bound",
        {"plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{plugins}/own_github.py"}]},
        frozenset(TOKENS),
    )
    calls: Final = _calls_carrying(bound.guardrail, f"github {GITHUB_TOKEN}\nown {OWN_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(bound),))) as rig:
        rig.wire.drain()
        _assert_redacted(rig, calls, bound.guardrail, {"Own Token": OWN_TOKEN}, exact=True)


def _assert_failed_closed(rig: Rig, closed: Sequence[Call], served: Sequence[Call]) -> tuple[Request, ...]:
    refused: Final = _burst(rig.proxy, closed)
    answered: Final = _burst(rig.proxy, served)
    captured: Final = rig.wire.drain()
    for call, response in zip(closed, refused):
        assert response.status_code == 500, (call, response.status_code, response.text)
        assert not _attempts(captured, call.marker), call
    for call, response in zip(served, answered):
        assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
        assert len(_attempts(captured, call.marker)) == 1, call
    return captured


RAISES_ON_IMPORT: Final = {
    "runtime-error": ("GitHubTokenCustomDetector", "raise RuntimeError('own plugin settings are not set')\n"),
    "stop-iteration-under-a-builtin-name": ("AWSKeyDetector", "next(iter(()))\n"),
}


@pytest.mark.parametrize("error", tuple(RAISES_ON_IMPORT))
def test_own_plugin_file_defining_a_bundled_name_that_raises_on_import_fails_its_guardrail_closed(
    tmp_path: Path, error: str
) -> None:
    name, raise_statement = RAISES_ON_IMPORT[error]
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "raising.py").write_text(PLUGIN_HEADER + _detector_class(name, "Own Token", "owntok") + raise_statement)
    raising: Final = Variant(
        "hs-own-raising",
        {"plugins_used": [{"name": name, "path": f"file://{plugins}/raising.py"}]},
        frozenset(TOKENS),
    )
    line: Final = f"github {GITHUB_TOKEN}\naws {SECRET}\nown {OWN_TOKEN}"
    closed: Final = _calls_carrying(raising.guardrail, line)
    unguarded: Final = tuple(Call(call.endpoint, (), call.stream, _marker(), line) for call in closed)
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(raising),))) as rig:
        rig.wire.drain()
        _assert_failed_closed(rig, closed, unguarded)


def test_guardrails_listing_the_same_plugin_files_in_opposite_orders_each_keep_their_own_order(
    tmp_path: Path,
) -> None:
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "own_rev.py").write_text(
        PLUGIN_HEADER
        + _detector_class("OpenAIApiKeyDetector", "Own OpenAI Key", "ownshared")
        + _detector_class("OwnDetector", "Own Token", "owntok")
    )
    bundled: Final[JsonValue] = {
        "name": "OpenAIApiKeyDetector",
        "path": f"file://{BUNDLED_PLUGINS / 'openai_api_key.py'}",
    }
    own: Final[JsonValue] = {"name": "OwnDetector", "path": f"file://{plugins}/own_rev.py"}
    bundled_first: Final = Variant("hs-bundled-file-first", {"plugins_used": [bundled, own]}, frozenset(TOKENS))
    own_first: Final = Variant("hs-own-file-first", {"plugins_used": [own, bundled]}, frozenset(TOKENS))
    redacted: Final = {
        bundled_first.guardrail: {"Strict OpenAI API Key": OPENAI_KEY, "Own Token": OWN_TOKEN},
        own_first.guardrail: {"Own OpenAI Key": OWN_SHARED_TOKEN, "Own Token": OWN_TOKEN},
    }
    line: Final = f"key {OPENAI_KEY}\nown {OWN_SHARED_TOKEN}\nown {OWN_TOKEN}"
    configure: Final = _configure((_guardrail(bundled_first), _guardrail(own_first)))
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        rig.wire.drain()
        for guardrail in (bundled_first.guardrail, own_first.guardrail) * 2:
            _assert_redacted(rig, _calls_carrying(guardrail, line), guardrail, redacted[guardrail], exact=True)


FAILS_TO_LOAD: Final = {
    "sys-exit": "import sys\n\nsys.exit('own plugin settings are not set')\n",
    "keyboard-interrupt": "raise KeyboardInterrupt('own plugin import interrupted')\n",
    "own-base-exception": "class OwnPluginAbort(BaseException):\n    pass\n\n\nraise OwnPluginAbort('own plugin import aborted')\n",
    "lists-a-class-it-cannot-load": "def __dir__():\n    return ['OwnDetector', 'LazyDetector']\n\n\n"
    "def __getattr__(name):\n    if name == 'LazyDetector':\n        from own_missing_vendor_package import LazyDetector\n\n"
    "        return LazyDetector\n    raise AttributeError(name)\n",
    "exits-while-its-classes-are-listed": "def __dir__():\n    return ['OwnDetector', 'LazyDetector']\n\n\n"
    "def __getattr__(name):\n    if name == 'LazyDetector':\n        raise SystemExit('own plugin settings are not set')\n"
    "    raise AttributeError(name)\n",
}


@pytest.mark.parametrize("failure", tuple(FAILS_TO_LOAD))
def test_own_plugin_file_that_fails_to_load_fails_only_its_own_guardrails(tmp_path: Path, failure: str) -> None:
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "exiting.py").write_text(
        PLUGIN_HEADER + _detector_class("OwnDetector", "Own Token", "owntok") + FAILS_TO_LOAD[failure]
    )
    entries: Final[JsonValue] = {"plugins_used": [{"name": "OwnDetector", "path": f"file://{plugins}/exiting.py"}]}
    defaults: Final = VARIANTS["defaults"]
    exiting: Final = Variant("hs-exiting", entries, frozenset(TOKENS))
    logged: Final = Variant("hs-exiting-logged", entries, frozenset(TOKENS))
    configure: Final = _configure(
        (
            _guardrail(defaults, default_on=True),
            _guardrail(exiting),
            _guardrail(logged, default_on=True, mode="logging_only"),
        )
    )
    closed: Final = _calls_carrying(exiting.guardrail, f"own {OWN_TOKEN}")
    served: Final = _default_on_calls(len(closed))
    with tool_rig(tmp_path, _peer, configure=configure) as rig:
        workers: Final = rig.owned.worker_pids()
        assert len(workers) == 2, workers
        rig.wire.drain()
        captured: Final = _assert_failed_closed(rig, closed, served)
        for call in served:
            _assert_kept(call.endpoint, _attempts(captured, call.marker)[0], defaults.kept)
            _assert_masked(_guardrail_runs(_spend_row(rig, call.marker))[defaults.guardrail], defaults.kept)
        for _ in range(4):
            applied = rig.proxy.request(
                "POST", "/guardrails/apply_guardrail", {"guardrail_name": defaults.guardrail, "text": CONTENT}
            )
            assert applied.status_code == 200 and SECRET not in applied.text, applied.text
        eventually(
            lambda: _log_lines(rig, f"Guardrail {logged.guardrail}: logging_only scan raised"),
            lambda lines: len(lines) > 0,
            seconds=30,
        )
        assert rig.owned.worker_pids() == workers, (sorted(workers), sorted(rig.owned.worker_pids()))


NUL_PATH_ENTRIES: Final = {
    "own-name": ("OwnDetector", "own\x00.py"),
    "bundled-name": ("GitHubTokenCustomDetector", "github_token\x00.py"),
}


@pytest.mark.parametrize("entry", tuple(NUL_PATH_ENTRIES))
def test_plugin_path_holding_a_nul_character_fails_its_guardrail_closed(tmp_path: Path, entry: str) -> None:
    name, file_name = NUL_PATH_ENTRIES[entry]
    nul: Final = Variant(
        "hs-nul-path", {"plugins_used": [{"name": name, "path": f"file://{tmp_path}/{file_name}"}]}, frozenset(TOKENS)
    )
    defaults: Final = VARIANTS["defaults"]
    line: Final = f"github {GITHUB_TOKEN}"
    closed: Final = _calls_carrying(nul.guardrail, line)
    served: Final = tuple(Call(call.endpoint, (defaults.guardrail,), call.stream, _marker(), line) for call in closed)
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(defaults), _guardrail(nul)))) as rig:
        rig.wire.drain()
        captured: Final = _assert_failed_closed(rig, closed, served)
        for call in served:
            sent = _attempts(captured, call.marker)[0]
            _assert_kept(call.endpoint, sent, defaults.kept)
            assert GITHUB_TOKEN not in json.dumps(sent), (call, sent)
            _assert_masked(_guardrail_runs(_spend_row(rig, call.marker))[defaults.guardrail], defaults.kept)
        applied: Final = rig.proxy.request(
            "POST", "/guardrails/apply_guardrail", {"guardrail_name": nul.guardrail, "text": line}
        )
        assert applied.status_code == 500, (applied.status_code, applied.text)


LINKED_PLUGIN: Final = (
    "import re\nfrom pathlib import Path\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
    "class LinkedDetector(RegexBasedDetector):\n    secret_type = 'Own Token'\n"
    "    denylist = (re.compile((Path(__file__).parent / 'pattern.txt').read_text().strip()),)\n"
)


@pytest.mark.parametrize("layout", ("data-beside-the-link", "target-without-py-suffix"))
def test_own_plugin_file_given_as_a_link_loads_from_the_path_it_gives(tmp_path: Path, layout: str) -> None:
    store: Final = tmp_path / "store"
    store.mkdir()
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    target: Final = store / ("linked.py" if layout == "data-beside-the-link" else "sha256-0123abcd")
    target.write_text(LINKED_PLUGIN)
    (store / "pattern.txt").write_text("unused_[0-9a-f]{20}")
    (plugins / "pattern.txt").write_text("owntok_[0-9a-f]{20}")
    (plugins / "linked.py").symlink_to(target)
    linked: Final = Variant(
        "hs-linked",
        {"plugins_used": [{"name": "LinkedDetector", "path": f"file://{plugins}/linked.py"}]},
        frozenset(TOKENS),
    )
    calls: Final = _calls_carrying(linked.guardrail, f"own {OWN_TOKEN}")
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(linked),))) as rig:
        rig.wire.drain()
        _assert_redacted(rig, calls, linked.guardrail, {"Own Token": OWN_TOKEN}, exact=True)


def _without_detect_secrets(directory: Path) -> Mapping[str, str]:
    package: Final = directory / "site-without-detect-secrets" / "detect_secrets"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'detect_secrets'\", name='detect_secrets')\n"
    )
    product_root: Final = Path(os.environ.get("INTEGRATION_PROXY_ROOT") or Path(__file__).resolve().parents[3])
    return {
        "PYTHONPATH": os.pathsep.join(
            (
                str(package.parent),
                str(product_root / "litellm" / "enterprise"),
                str(product_root),
                os.environ.get("PYTHONPATH", ""),
            )
        )
    }


def test_proxy_without_detect_secrets_installed_starts_and_fails_only_hide_secrets_scans(tmp_path: Path) -> None:
    named: Final = Variant("hs-named", None, frozenset(TOKENS))
    logged: Final = Variant("hs-logged", None, frozenset(TOKENS))
    configure: Final = _configure((_guardrail(named), _guardrail(logged, default_on=True, mode="logging_only")))
    closed: Final = _calls_carrying(named.guardrail, f"own {OWN_TOKEN}")
    served: Final = _default_on_calls(len(closed))
    with tool_rig(tmp_path, _peer, configure=configure, environment=_without_detect_secrets(tmp_path)) as rig:
        rig.wire.drain()
        _assert_failed_closed(rig, closed, served)
        eventually(
            lambda: _log_lines(rig, f"Guardrail {logged.guardrail}: logging_only scan raised"),
            lambda lines: len(lines) > 0,
            seconds=30,
        )


def _status_and_upstream_attempts(rig: Rig, guardrail: str) -> tuple[tuple[int, int], ...]:
    calls: Final = _calls_carrying(guardrail, f"own {OWN_TOKEN}")
    responses: Final = _burst(rig.proxy, calls)
    captured: Final = rig.wire.drain()
    return tuple(
        (response.status_code, len(_attempts(captured, call.marker))) for call, response in zip(calls, responses)
    )


def test_guardrails_added_through_the_api_without_detect_secrets_installed_fail_their_requests_closed(
    tmp_path: Path,
) -> None:
    own: Final = OWN_PLUGIN_FILES["own-class"]
    (tmp_path / own.file_name).write_text(own.source())
    added: Final = (
        Variant("hs-api-defaults", None, frozenset(TOKENS)),
        Variant("hs-api-no-base64", NO_BASE64, frozenset(TOKENS)),
        Variant(
            "hs-api-own-file",
            {"plugins_used": [{"name": own.class_name, "path": f"file://{tmp_path / own.file_name}"}]},
            frozenset(TOKENS),
        ),
    )
    general: Final[Mapping[str, JsonValue]] = {"store_model_in_db": True, "proxy_config_reload_interval_seconds": 5}
    served: Final = _default_on_calls(10)
    with tool_rig(
        tmp_path, _peer, configure=_configure((), general), environment=_without_detect_secrets(tmp_path)
    ) as rig:
        for variant in added:
            created = rig.proxy.request("POST", "/guardrails", {"guardrail": _guardrail(variant)})
            assert created.status_code == 200, created.text
        for variant in added:
            eventually(
                partial(_status_and_upstream_attempts, rig, variant.guardrail),
                lambda observed: all(value == (500, 0) for value in observed),
                seconds=90,
            )
        _assert_failed_closed(rig, (), served)


PLAIN_NAME_PLUGINS: Final = {
    "plugins-used": Variant("hs-plain-names", {"plugins_used": ["AWSKeyDetector"]}, frozenset()),
    "plugins-used-and-removed": Variant(
        "hs-plain-names",
        {"plugins_used": ["AWSKeyDetector"], "plugins_removed": [{"name": "AWSKeyDetector"}]},
        frozenset(),
    ),
}


@pytest.mark.parametrize("config", tuple(PLAIN_NAME_PLUGINS))
def test_plugins_used_of_plain_names_fails_every_request_closed(tmp_path: Path, config: str) -> None:
    plain: Final = PLAIN_NAME_PLUGINS[config]
    calls: Final = _default_on_calls(len(SHAPES) * 2)
    with tool_rig(tmp_path, _peer, configure=_configure((_guardrail(plain, default_on=True),))) as rig:
        rig.wire.drain()
        responses: Final = _burst(rig.proxy, calls)
        captured: Final = rig.wire.drain()
        skipped: Final = _log_lines(rig, f"Skipping guardrail '{plain.guardrail}'")
        assert not skipped, skipped
        for call, response in zip(calls, responses):
            assert response.status_code == 500, (call, response.status_code, response.text)
            assert not _attempts(captured, call.marker), call
        assert not any(SECRET.encode() in request.body for request in captured), len(captured)


def test_upstream_outage_while_scanning_keeps_values_redacted_and_recovers(tmp_path: Path) -> None:
    outage: Final = threading.Event()

    def respond(request: Request) -> Reply:
        if request.method == "POST" and outage.is_set():
            return Reply(
                status=503,
                body=json.dumps(
                    {"type": "error", "error": {"type": "overloaded_error", "message": "scripted upstream outage"}}
                ).encode(),
            )
        return _peer(request)

    variant: Final = VARIANTS["plugins-removed"]
    with tool_rig(tmp_path, respond, configure=_configure((_guardrail(variant, default_on=True),))) as rig:
        down: Final = _default_on_calls(20)
        outage.set()
        rig.wire.drain()
        failed: Final = _burst(rig.proxy, down)
        failed_attempts: Final = rig.wire.drain()
        outage.clear()
        for call, response in zip(down, failed):
            assert response.status_code >= 500 and "scripted upstream outage" in response.text, (call, response.text)
            attempts = _attempts(failed_attempts, call.marker)
            assert len(attempts) == 1, (call, attempts)
            _assert_kept(call.endpoint, attempts[0], variant.kept)
        # a killed worker loses the spend rows still queued in its memory, so the failure rows land before the kill
        for call in down:
            row = _spend_row(rig, call.marker)
            assert row["status"] == "failure", (call, row)
            _assert_masked(_guardrail_runs(row)[variant.guardrail], variant.kept)
        workers: Final = rig.owned.worker_pids()
        assert len(workers) == 2, workers
        recovered: Final = _default_on_calls(20)
        with rig.owned.replacing_worker(min(workers)) as kill:
            kill()
            served: Final = _burst(rig.proxy, recovered)
        after_replacement: Final = _default_on_calls(10)
        served_after: Final = _burst(rig.proxy, after_replacement)
        recovered_attempts: Final = rig.wire.drain()
        assert min(workers) not in rig.owned.worker_pids() and len(rig.owned.worker_pids()) == 2
        for call, response in zip((*recovered, *after_replacement), (*served, *served_after)):
            assert response.status_code == 200 and "accepted" in response.text, (call, response.text)
            attempts = _attempts(recovered_attempts, call.marker)
            assert len(attempts) == 1, (call, attempts)
            _assert_kept(call.endpoint, attempts[0], variant.kept)
        for call in (*recovered, *after_replacement):
            row = _spend_row(rig, call.marker)
            assert row["status"] == "success", (call, row)
            _assert_masked(_guardrail_runs(row)[variant.guardrail], variant.kept)


def _stored_params(rig: Rig, name: str) -> tuple[JsonValue, ...]:
    return tuple(
        row["litellm_params"]
        for row in read_rows(
            'SELECT litellm_params FROM "LiteLLM_GuardrailsTable" WHERE guardrail_name=%s',
            (name,),
            database_url=rig.database_url,
        )
    )


def _kept_on_every_call(rig: Rig, guardrail: str) -> tuple[tuple[int, frozenset[str]], ...]:
    calls: Final = tuple(Call("chat", (guardrail,), marker=_marker()) for _ in range(6))
    rig.wire.drain()
    responses: Final = tuple(_send(rig.proxy, call) for call in calls)
    captured: Final = rig.wire.drain()
    return tuple(
        (
            response.status_code,
            frozenset(name for name, value in TOKENS.items() if value in json.dumps(_attempts(captured, call.marker))),
        )
        for call, response in zip(calls, responses)
    )


def _stored_config(rig: Rig, name: str) -> JsonValue:
    params: Final = _stored_params(rig, name)
    assert len(params) == 1 and isinstance(params[0], dict), params
    return params[0]["detect_secrets_config"]


def test_stored_guardrail_with_malformed_plugins_removed_loads_and_scans_with_plugins_used(tmp_path: Path) -> None:
    general: Final[Mapping[str, JsonValue]] = {"store_model_in_db": True, "proxy_config_reload_interval_seconds": 5}
    stored: Final = Variant(
        f"hs-stored-{uuid.uuid4().hex[:8]}",
        {"plugins_used": [{"name": "AWSKeyDetector"}, {"name": "Base64HighEntropyString", "limit": 4.5}]},
        frozenset({"beamer", "bittrex"}),
    )
    malformed: Final[JsonValue] = {"plugins_used": [{"name": "AWSKeyDetector"}], "plugins_removed": ["AWSKeyDetector"]}
    aws_only: Final = (200, AWS_ONLY.kept)
    with tool_rig(tmp_path, _peer, configure=_configure((), general)) as rig:
        accepted: Final = rig.proxy.request(
            "POST", "/guardrails", {"guardrail": _guardrail(Variant("hs-stored-malformed", malformed, frozenset()))}
        )
        assert accepted.status_code == 200, accepted.text
        assert _stored_config(rig, "hs-stored-malformed") == malformed
        eventually(
            lambda: _kept_on_every_call(rig, "hs-stored-malformed"),
            lambda observed: all(value == aws_only for value in observed),
            seconds=90,
        )

        created: Final = rig.proxy.post("/guardrails", {"guardrail": _guardrail(stored)})
        identity: Final = created["guardrail_id"]
        assert isinstance(identity, str), created
        eventually(
            lambda: _kept_on_every_call(rig, stored.guardrail),
            lambda observed: all(value == (200, stored.kept) for value in observed),
            seconds=90,
        )

        update: Final = _guardrail(Variant(stored.guardrail, malformed, frozenset()))
        updated: Final = rig.proxy.request("PUT", f"/guardrails/{identity}", {"guardrail": update})
        assert updated.status_code == 200, updated.text
        assert _stored_config(rig, stored.guardrail) == malformed
        eventually(
            lambda: _kept_on_every_call(rig, stored.guardrail),
            lambda observed: all(value == aws_only for value in observed),
            seconds=90,
        )

        legacy: Final = f"hs-legacy-{uuid.uuid4().hex[:8]}"
        write_rows(
            'INSERT INTO "LiteLLM_GuardrailsTable" (guardrail_id, guardrail_name, litellm_params, updated_at) '
            "VALUES (%s, %s, %s::jsonb, now())",
            (
                str(uuid.uuid4()),
                legacy,
                json.dumps(_guardrail(Variant(legacy, malformed, frozenset()))["litellm_params"]),
            ),
            database_url=rig.database_url,
        )
        eventually(
            lambda: _kept_on_every_call(rig, legacy),
            lambda observed: all(value == aws_only for value in observed),
            seconds=90,
        )
        skipped: Final = _log_lines(rig, f"skipping guardrail '{legacy}'")
        assert not skipped, skipped
