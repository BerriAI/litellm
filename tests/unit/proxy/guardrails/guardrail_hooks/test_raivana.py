from __future__ import annotations

import asyncio
import importlib.metadata
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail, GuardrailSetupError
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_endpoints import (
    CreateGuardrailRequest,
    create_guardrail,
    get_guardrail_ui_settings,
    get_provider_specific_params,
)
from litellm.proxy.guardrails.guardrail_hooks.raivana import RaivanaGuardrail, initialize_guardrail
from litellm.proxy.guardrails.guardrail_hooks.raivana.raivana import (
    MISSING_PACKAGE_MESSAGE,
    PACKAGE_MODULE,
    load_base,
    package_guardrail,
)
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.types.guardrails import Guardrail, LitellmParams
from litellm.types.proxy.guardrails.guardrail_hooks.raivana import (
    RaivanaGuardrailConfigModel,
    RaivanaGuardrailConfigModelOptionalParams,
)

PACKAGE_INSTALLED: Final = any(dist.name == "raivana" for dist in importlib.metadata.distributions())
SERVERS: Final = {"filesystem": "filesystem", "fetch": "fetch"}


class _RecordingGuardrail(CustomGuardrail):
    def __init__(
        self,
        *,
        guardrail_name: str | None = None,
        event_hook: object = None,
        default_on: bool | None = None,
        stream_scope: object = None,
        **settings: object,
    ) -> None:
        super().__init__(guardrail_name=guardrail_name, default_on=bool(default_on), stream_scope=stream_scope)
        self.given = {
            "guardrail_name": guardrail_name,
            "event_hook": event_hook,
            "default_on": default_on,
            "stream_scope": stream_scope,
            **settings,
        }


class _RefusesUnknownManifest(_RecordingGuardrail):
    def __init__(self, **settings: object) -> None:
        servers: Final = settings.get("servers")
        if isinstance(servers, dict) and "no-such-manifest" in servers.values():
            raise ValueError("unknown Raivana manifest ids ['no-such-manifest']")
        super().__init__(**settings)


def _params(**extras: object) -> LitellmParams:
    return LitellmParams(guardrail="raivana", mode="post_call", default_on=True, **extras)


def _guardrail(litellm_params: LitellmParams, name: str = "raivana") -> Guardrail:
    return Guardrail(guardrail_name=name, litellm_params=litellm_params)


def _init(litellm_params: LitellmParams) -> _RecordingGuardrail:
    callback: Final = initialize_guardrail(
        litellm_params, _guardrail(litellm_params), guardrail_cls=_RecordingGuardrail
    )
    assert isinstance(callback, _RecordingGuardrail)
    return callback


@pytest.fixture(autouse=True)
def _isolate_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])


def test_hands_the_entry_and_every_setting_to_the_package() -> None:
    callback: Final = _init(
        _params(
            servers=SERVERS,
            tool_legs={"send_*": "E"},
            unknown_tool_legs="PE",
            enforcement="log",
            stream_scope="streaming",
        )
    )

    assert callback.given == {
        "guardrail_name": "raivana",
        "event_hook": "post_call",
        "default_on": True,
        "stream_scope": "streaming",
        "servers": SERVERS,
        "tool_legs": {"send_*": "E"},
        "unknown_tool_legs": "PE",
        "enforcement": "log",
    }
    assert litellm.callbacks == [callback]


def test_hands_each_entry_its_own_name_phase_and_default_on() -> None:
    litellm_params: Final = LitellmParams(guardrail="raivana", mode="post_call", default_on=False)
    callback: Final = initialize_guardrail(
        litellm_params, _guardrail(litellm_params, "raivana-strict"), guardrail_cls=_RecordingGuardrail
    )

    assert isinstance(callback, _RecordingGuardrail)
    assert (callback.given["guardrail_name"], callback.given["event_hook"], callback.given["default_on"]) == (
        "raivana-strict",
        "post_call",
        False,
    )


def test_an_untouched_ui_form_leaves_every_setting_to_the_package() -> None:
    model: Final = RaivanaGuardrailConfigModel()
    optional: Final = RaivanaGuardrailConfigModelOptionalParams()
    callback: Final = _init(_params(**model.model_dump(exclude={"optional_params"}), **optional.model_dump()))

    assert set(callback.given) == {"guardrail_name", "event_hook", "default_on", "stream_scope"}


def test_a_setting_the_package_refuses_is_a_setup_error_and_adds_no_callback() -> None:
    litellm_params: Final = _params(servers={"files": "no-such-manifest"})

    with pytest.raises(GuardrailSetupError, match="no-such-manifest"):
        initialize_guardrail(litellm_params, _guardrail(litellm_params), guardrail_cls=_RefusesUnknownManifest)

    assert litellm.callbacks == []


@pytest.mark.asyncio
async def test_ui_offers_raivana_fields_without_the_package() -> None:
    assert RaivanaGuardrail.get_config_model() is RaivanaGuardrailConfigModel

    fields: Final = (await get_provider_specific_params())["raivana"]

    assert fields["ui_friendly_name"] == "Raivana"
    assert (fields["servers"]["type"], fields["servers"]["required"]) == ("dict", False)
    assert set(fields["optional_params"]["fields"]) == {"tool_legs", "unknown_tool_legs", "enforcement"}
    assert fields["optional_params"]["fields"]["enforcement"]["options"] == ["block", "log"]
    assert [name for name, field in fields["optional_params"]["fields"].items() if "default_value" in field] == []


@pytest.mark.asyncio
async def test_ui_offers_the_response_phase_and_not_the_request_phase() -> None:
    modes: Final = (await get_guardrail_ui_settings()).supported_modes_by_provider["raivana"]

    assert "post_call" in modes
    assert "pre_call" not in modes
    assert "during_call" not in modes


def test_only_a_guardrail_class_from_the_package_is_taken() -> None:
    assert package_guardrail(SimpleNamespace(RaivanaGuardrail=_RecordingGuardrail)) is _RecordingGuardrail
    assert package_guardrail(SimpleNamespace()) is None
    assert package_guardrail(SimpleNamespace(RaivanaGuardrail=object())) is None
    assert package_guardrail(SimpleNamespace(RaivanaGuardrail=ValueError)) is None


def test_builds_on_the_package_s_guardrail_class() -> None:
    assert load_base({PACKAGE_MODULE: SimpleNamespace(RaivanaGuardrail=_RecordingGuardrail)}.__getitem__) is (
        _RecordingGuardrail
    )


@pytest.mark.parametrize(
    "cause",
    [
        ModuleNotFoundError("No module named 'raivana'", name="raivana"),
        ModuleNotFoundError("No module named 'raivana.litellm_guardrail'", name="raivana.litellm_guardrail"),
    ],
)
def test_without_the_package_or_with_one_too_old_building_the_guardrail_names_what_to_install(
    cause: ModuleNotFoundError,
) -> None:
    def import_module(name: str) -> object:
        raise cause

    with pytest.raises(ImportError, match="pip install") as raised:
        load_base(import_module)(guardrail_name="raivana")

    assert str(raised.value) == MISSING_PACKAGE_MESSAGE
    assert raised.value.__cause__ is cause


@pytest.mark.parametrize(
    "cause",
    [
        ModuleNotFoundError("No module named 'litellm.gone'", name="litellm.gone"),
        ModuleNotFoundError("No module named 'raivana_extra'", name="raivana_extra"),
        ImportError("cannot import name 'Moved' from 'litellm.types'", name="litellm.types"),
        AttributeError("module 'litellm' has no attribute 'moved'"),
    ],
)
def test_an_installed_package_that_fails_to_load_says_so_instead_of_asking_to_install_it(cause: Exception) -> None:
    def import_module(name: str) -> object:
        raise cause

    with pytest.raises(ImportError, match="installed but its LiteLLM guardrail failed to load") as raised:
        load_base(import_module)(guardrail_name="raivana")

    assert str(cause) in str(raised.value)
    assert MISSING_PACKAGE_MESSAGE not in str(raised.value)
    assert raised.value.__cause__ is cause


@pytest.mark.skipif(PACKAGE_INSTALLED, reason="exercises the missing-package fallback")
def test_missing_package_fails_at_config_load_with_install_hint() -> None:
    with pytest.raises(GuardrailSetupError, match="pip install") as raised:
        InMemoryGuardrailHandler().initialize_guardrail(_guardrail(_params(servers=SERVERS)))

    assert not isinstance(raised.value, (ValueError, TypeError))
    assert litellm.callbacks == []


@pytest.mark.asyncio
async def test_creating_a_guardrail_the_package_refuses_answers_400_and_removes_the_row(mocker) -> None:
    from unittest.mock import AsyncMock

    litellm_params: Final = {
        "guardrail": "raivana",
        "mode": "post_call",
        "default_on": True,
        "servers": {"files": "no-such-manifest"},
    }
    row: Final = {"guardrail_name": "raivana-refused", "litellm_params": litellm_params, "guardrail_info": {}}
    registry: Final = mocker.Mock(add_guardrail_to_db=AsyncMock(return_value={**row, "guardrail_id": "refused"}))
    mocker.patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry)
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mocker.Mock())
    mocker.patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler())
    delete_row: Final = mocker.patch("litellm.proxy.guardrails.guardrail_endpoints._delete_guardrail_row", AsyncMock())

    with pytest.raises(HTTPException) as refused:
        await create_guardrail(
            CreateGuardrailRequest(guardrail=row),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert refused.value.status_code == 400
    delete_row.assert_awaited_once()
    assert litellm.callbacks == []


def _tool_call(name: str) -> dict[str, object]:
    return {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}}


def _history(*names: str) -> dict[str, object]:
    turns: Final = tuple(
        message
        for index, name in enumerate(names)
        for message in (
            {"role": "assistant", "content": None, "tool_calls": [{**_tool_call(name), "id": f"call_{index}"}]},
            {"role": "tool", "tool_call_id": f"call_{index}", "content": "ok"},
        )
    )
    return {"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "go"}, *turns]}


def _loaded_from_config() -> CustomGuardrail:
    InMemoryGuardrailHandler().initialize_guardrail(_guardrail(_params(servers=SERVERS)))
    loaded: Final = [callback for callback in litellm.callbacks if isinstance(callback, RaivanaGuardrail)]
    assert len(loaded) == 1
    return loaded[0]


@pytest.mark.skipif(not PACKAGE_INSTALLED, reason="needs raivana")
def test_the_configured_guardrail_refuses_only_the_step_that_completes_the_trifecta() -> None:
    guardrail: Final = _loaded_from_config()

    def respond(history: tuple[str, ...], requested: str) -> None:
        asyncio.run(
            guardrail.apply_guardrail(
                {"texts": [], "tool_calls": [_tool_call(requested)]}, _history(*history), "response"
            )
        )

    respond((), "filesystem-read_text_file")
    respond(("filesystem-read_text_file",), "fetch-fetch")
    respond(("fetch-fetch", "fetch-fetch"), "fetch-fetch")
    with pytest.raises(HTTPException) as refused:
        respond(("filesystem-read_text_file", "fetch-fetch"), "fetch-fetch")

    assert refused.value.status_code == 400


@pytest.mark.skipif(not PACKAGE_INSTALLED, reason="needs raivana")
def test_the_configured_guardrail_holds_streamed_tool_calls_until_the_stream_ends() -> None:
    guardrail: Final = _loaded_from_config()

    assert getattr(guardrail, "streaming_end_of_stream_only", False) is True
    assert getattr(guardrail, "streaming_hold_tool_calls", False) is True
