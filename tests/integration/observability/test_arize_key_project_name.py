from __future__ import annotations

import operator
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Final

from _openinference_support import Rig, _json_object, _rig
from integration._support.client import Gateway
from integration._support.otlp_sink import Span, decode_spans
from integration._support.wire import Request, Wire
from pydantic import JsonValue
from test_arize_key_credential_reference import (
    AMBIENT_ARIZE_ENVIRONMENT,
    CREDENTIAL_CONFIG,
    SECRET_API_KEY,
    SECRET_ENVIRONMENT,
    SECRET_SPACE_ID,
    _carries,
    _chat,
    _drains,
    _echo_marker,
    _reference_entry,
)

ENV_PROJECT: Final = "proxy-default"
INLINE_SPACE_ID: Final = "inline-space-" + uuid.uuid4().hex
INLINE_API_KEY: Final = "inline-arize-key-" + uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class KeyCase:
    label: str
    entry: Mapping[str, JsonValue]
    project: str
    credentials: tuple[str, str]


def _inline_entry(project: str | None = None) -> dict[str, JsonValue]:
    return {
        "callback_name": "arize",
        "callback_type": "success",
        "callback_vars": {
            "arize_space_id": INLINE_SPACE_ID,
            "arize_api_key": INLINE_API_KEY,
            **({} if project is None else {"arize_project_name": project}),
        },
    }


def _referenced_entry(project: str) -> dict[str, JsonValue]:
    return {**_reference_entry(), "callback_vars": {"arize_project_name": project}}


INLINE_CREDENTIALS: Final = (INLINE_SPACE_ID, INLINE_API_KEY)
ENV_ONLY: Final = KeyCase("inline, no project", _inline_entry(), ENV_PROJECT, INLINE_CREDENTIALS)
KEY_CASES: Final = (
    KeyCase("inline, proj-a", _inline_entry("proj-a"), "proj-a", INLINE_CREDENTIALS),
    KeyCase("inline, proj-b", _inline_entry("proj-b"), "proj-b", INLINE_CREDENTIALS),
    KeyCase("credential reference, proj-c", _referenced_entry("proj-c"), "proj-c", (SECRET_SPACE_ID, SECRET_API_KEY)),
    ENV_ONLY,
)


def _project_rig(gateway: Gateway, directory: Path) -> AbstractContextManager[Rig]:
    return _rig(
        gateway,
        directory,
        _echo_marker,
        extra_config=CREDENTIAL_CONFIG,
        environment={**SECRET_ENVIRONMENT, "ARIZE_PROJECT_NAME": ENV_PROJECT},
        remove_environment=AMBIENT_ARIZE_ENVIRONMENT,
        disabled_environment=AMBIENT_ARIZE_ENVIRONMENT,
    )


def _exports_by_label(
    destination: Wire, markers: Mapping[str, str], seconds: float = 30
) -> dict[str, tuple[Request, ...]]:
    deadline: Final = time.monotonic() + seconds

    def arrived(batch: tuple[Request, ...]) -> bool:
        return all(any(_carries(request, marker) for request in batch) for marker in markers.values())

    received: Final = next(
        batch
        for batch in accumulate(_drains(destination), operator.add)
        if arrived(batch) or time.monotonic() >= deadline
    )
    exports: Final = {
        label: tuple(request for request in received if _carries(request, marker)) for label, marker in markers.items()
    }
    missing: Final = sorted(label for label, requests in exports.items() if not requests)
    assert not missing, f"no span reached the destination for {missing}"
    return exports


def _decoded(requests: tuple[Request, ...]) -> Iterator[Span]:
    for request in requests:
        yield from decode_spans(request.body, request.headers.get("content-type", ""))


def _resource(requests: tuple[Request, ...]) -> dict[str, str]:
    views: Final = frozenset(
        tuple(sorted((name, str(value)) for name, value in span["resource"].items())) for span in _decoded(requests)
    )
    assert len(views) == 1, views
    return dict(next(iter(views)))


def _credentials(requests: tuple[Request, ...]) -> frozenset[tuple[str | None, str | None]]:
    lowered: Final = tuple({name.lower(): value for name, value in request.headers.items()} for request in requests)
    return frozenset((headers.get("arize-space-id"), headers.get("api_key")) for headers in lowered)


def _without_project(resource: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in resource.items() if name != "model_id"}


def test_each_key_exports_to_its_own_arize_project(gateway: Gateway, tmp_path: Path) -> None:
    markers: Final = {case.label: "project-" + uuid.uuid4().hex for case in KEY_CASES}
    with _project_rig(gateway, tmp_path) as rig, rig.proxy.scenario() as scenario:
        for case in KEY_CASES:
            _chat(rig.proxy, rig.model, scenario.key(metadata={"logging": [dict(case.entry)]}), markers[case.label])
        exports: Final = _exports_by_label(rig.destination, markers)

    assert {label: _credentials(requests) for label, requests in exports.items()} == {
        case.label: frozenset({case.credentials}) for case in KEY_CASES
    }
    resources: Final = {label: _resource(requests) for label, requests in exports.items()}
    assert {label: resource.get("model_id") for label, resource in resources.items()} == {
        case.label: case.project for case in KEY_CASES
    }
    assert {label: _without_project(resource) for label, resource in resources.items()} == {
        case.label: _without_project(resources[ENV_ONLY.label]) for case in KEY_CASES
    }


def test_a_request_cannot_move_a_key_out_of_its_arize_project(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = "injected-" + uuid.uuid4().hex
    with _project_rig(gateway, tmp_path) as rig, rig.proxy.scenario() as scenario:
        key: Final = scenario.key(metadata={"logging": [_inline_entry("proj-a")]})
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": rig.model,
                "messages": [{"role": "user", "content": marker}],
                "arize_project_name": "body-project",
                "metadata": {"trace_marker": marker, "arize_project_name": "metadata-project"},
                "cache": {"no-cache": True},
            },
            key=key,
        )
        assert response.status_code == 200, response.text
        exports: Final = _exports_by_label(rig.destination, {"injected": marker})
        upstream: Final = tuple(
            _json_object(request.body) for request in rig.provider.drain() if marker.encode() in request.body
        )

    assert _resource(exports["injected"]).get("model_id") == "proj-a"
    assert len(upstream) == 1, upstream
    assert "arize_project_name" not in upstream[0], upstream[0]
