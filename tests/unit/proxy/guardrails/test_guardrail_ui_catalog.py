from typing import Final, cast

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.guardrail_endpoints import (
    get_guardrail_ui_settings,
    get_provider_specific_params,
)
from litellm.proxy.guardrails.guardrail_registry import (
    InMemoryGuardrailHandler,
    guardrail_class_registry,
    guardrail_initializer_registry,
)
from litellm.proxy.guardrails.guardrail_ui_catalog import (
    CUSTOM_UI_FORM_PROVIDERS,
    INTENTIONAL_UI_EXCLUSIONS,
)
from litellm.types.guardrails import Guardrail, LitellmParams, SupportedGuardrailIntegrations


@pytest.mark.asyncio
async def test_every_registered_backend_guardrail_has_a_ui_path():
    settings: Final = await get_guardrail_ui_settings()
    provider_params: Final = await get_provider_specific_params()

    catalog_by_id: Final = {entry.provider_id: entry for entry in settings.ui_catalog}
    registered_ids: Final = (
        {member.value for member in SupportedGuardrailIntegrations}
        | set(guardrail_class_registry.keys())
        | set(guardrail_initializer_registry.keys())
    )

    missing_from_catalog: Final = sorted(registered_ids - set(catalog_by_id.keys()))
    assert not missing_from_catalog, f"Registered backend guardrails missing from ui_catalog: {missing_from_catalog}"

    for provider_id in sorted(registered_ids):
        entry: Final = catalog_by_id[provider_id]
        assert entry.display_name.strip(), f"{provider_id} has empty display_name"
        assert entry.description.strip(), f"{provider_id} has empty description"

        if provider_id in INTENTIONAL_UI_EXCLUSIONS:
            assert entry.show_in_garden is False, f"Excluded provider {provider_id} should not show in Garden"
            assert entry.show_in_dropdown is False, f"Excluded provider {provider_id} should not show in dropdown"
            assert entry.exclusion_reason, f"Excluded provider {provider_id} must include exclusion_reason"
            assert provider_id not in provider_params, (
                f"Excluded provider {provider_id} should not appear in provider_specific_params"
            )
            continue

        assert entry.show_in_garden is True, f"{provider_id} must appear in Guardrail Garden"
        assert entry.show_in_dropdown is True, f"{provider_id} must appear in Add Guardrail dropdown"
        assert entry.exclusion_reason is None, f"{provider_id} should not carry exclusion_reason"

        has_provider_params: Final = provider_id in provider_params
        has_custom_ui_form: Final = provider_id in CUSTOM_UI_FORM_PROVIDERS
        assert has_provider_params or has_custom_ui_form, (
            f"Registered backend guardrail '{provider_id}' has no UI configuration path: "
            "add a GuardrailConfigModel via get_config_model(), add it to CUSTOM_UI_FORM_PROVIDERS, "
            "or document it in INTENTIONAL_UI_EXCLUSIONS."
        )

        if entry.supported_modes:
            default_modes: Final = (
                [entry.default_mode] if isinstance(entry.default_mode, str) else list(entry.default_mode)
            )
            invalid_modes: Final = [mode for mode in default_modes if mode not in entry.supported_modes]
            assert not invalid_modes, (
                f"{provider_id} default_mode {default_modes} not in supported_modes {entry.supported_modes}"
            )


@pytest.mark.asyncio
async def test_provider_specific_params_has_no_blank_ui_friendly_names():
    provider_params: Final = await get_provider_specific_params()

    assert "custom_code" not in provider_params
    for provider_id, fields in provider_params.items():
        if "ui_friendly_name" in fields:
            assert isinstance(fields["ui_friendly_name"], str) and fields["ui_friendly_name"].strip(), (
                f"Provider '{provider_id}' has a blank ui_friendly_name in provider_specific_params"
            )


@pytest.mark.asyncio
async def test_newly_aligned_providers_are_in_ui_catalog():
    settings: Final = await get_guardrail_ui_settings()
    catalog_by_id: Final = {entry.provider_id: entry for entry in settings.ui_catalog}

    expected_visible_providers: Final = (
        "azure/prompt_shield",
        "azure/text_moderations",
        "compresr",
        "crowdstrike_aidr",
        "dynamoai",
        "generic_guardrail_api",
        "grayswan",
        "headroom",
        "hiddenlayer",
        "hide-secrets",
        "ibm_guardrails",
        "llm_as_a_judge",
        "mcp_end_user_permission",
        "mcp_jwt_signer",
        "mcp_security",
        "microsoft_purview",
        "noma_v2",
        "onyx",
        "ovalix",
        "qostodian_nexus",
        "qualifire",
        "rubrik",
        "semantic_guard",
        "singulr",
        "tool_permission",
        "tool_policy",
        "typesafe",
        "vigil_guard",
    )

    for provider_id in expected_visible_providers:
        assert provider_id in catalog_by_id, f"{provider_id} missing from ui_catalog"
        assert catalog_by_id[provider_id].show_in_garden is True, f"{provider_id} not shown in Garden"
        assert catalog_by_id[provider_id].show_in_dropdown is True, f"{provider_id} not shown in dropdown"

    assert catalog_by_id["lakera"].show_in_garden is False
    assert catalog_by_id["lakera"].show_in_dropdown is False
    assert catalog_by_id["lakera_v2"].show_in_garden is True
    assert catalog_by_id["custom_code"].show_in_garden is False
    assert catalog_by_id["custom_code"].show_in_dropdown is False


def test_router_backed_guardrail_sync_edit_and_restore_use_proxy_llm_router(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy import proxy_server

    sentinel_router: Final = object()

    class _RouterBackedTestGuardrail(CustomGuardrail):
        def __init__(self, guardrail_name: str, threshold: float, llm_router: object) -> None:
            super().__init__(guardrail_name=guardrail_name, event_hook="pre_call")
            self.threshold: Final = threshold
            self.llm_router: Final = llm_router

    def _init_router_backed(
        litellm_params: LitellmParams,
        guardrail: Guardrail,
        llm_router: object = None,
    ) -> _RouterBackedTestGuardrail:
        if llm_router is None:
            raise ValueError("llm_router is required")
        raw_threshold: Final = getattr(litellm_params, "similarity_threshold", 0.75)
        threshold: Final = 0.75 if raw_threshold is None else float(raw_threshold)
        if threshold < 0:
            raise ValueError("invalid threshold")
        callback: Final = _RouterBackedTestGuardrail(
            guardrail_name=guardrail["guardrail_name"],
            threshold=threshold,
            llm_router=llm_router,
        )
        litellm.logging_callback_manager.add_litellm_callback(callback)
        return callback

    provider_key: Final = "test_router_backed_guardrail"
    monkeypatch.setitem(guardrail_initializer_registry, provider_key, _init_router_backed)
    monkeypatch.setattr(proxy_server, "llm_router", sentinel_router)

    handler: Final = InMemoryGuardrailHandler()
    guardrail_id: Final = "gr-router-backed-1"

    try:
        initial_row: Final = cast(
            Guardrail,
            {
                "guardrail_id": guardrail_id,
                "guardrail_name": "semantic-test",
                "litellm_params": {
                    "guardrail": provider_key,
                    "mode": "pre_call",
                    "similarity_threshold": 0.5,
                },
            },
        )
        handler.sync_guardrail_from_db(guardrail=initial_row)
        initial_cb: Final = handler.guardrail_id_to_custom_guardrail[guardrail_id]
        assert isinstance(initial_cb, _RouterBackedTestGuardrail)
        assert initial_cb.threshold == 0.5
        assert initial_cb.llm_router is sentinel_router

        updated_row: Final = cast(
            Guardrail,
            {
                "guardrail_id": guardrail_id,
                "guardrail_name": "semantic-test",
                "litellm_params": {
                    "guardrail": provider_key,
                    "mode": "pre_call",
                    "similarity_threshold": 0.8,
                },
            },
        )
        handler.sync_guardrail_from_db(guardrail=updated_row)
        updated_cb: Final = handler.guardrail_id_to_custom_guardrail[guardrail_id]
        assert isinstance(updated_cb, _RouterBackedTestGuardrail)
        assert updated_cb.threshold == 0.8
        assert updated_cb.llm_router is sentinel_router

        invalid_row: Final = cast(
            Guardrail,
            {
                "guardrail_id": guardrail_id,
                "guardrail_name": "semantic-test",
                "litellm_params": {
                    "guardrail": provider_key,
                    "mode": "pre_call",
                    "similarity_threshold": -1.0,
                },
            },
        )
        with pytest.raises(ValueError, match="invalid threshold"):
            handler.sync_guardrail_from_db(guardrail=invalid_row)

        restored_cb: Final = handler.guardrail_id_to_custom_guardrail[guardrail_id]
        assert isinstance(restored_cb, _RouterBackedTestGuardrail)
        assert restored_cb is not updated_cb
        assert restored_cb.threshold == 0.8
        assert restored_cb.llm_router is sentinel_router
    finally:
        handler.delete_in_memory_guardrail(guardrail_id)


def test_semantic_guard_initialize_defaults_route_templates_when_omitted() -> None:
    import litellm
    from litellm.proxy.guardrails.guardrail_hooks.semantic_guard import (
        initialize_guardrail as init_semantic_guard,
    )

    class _FakeEmbeddingRouter:
        def embedding(
            self,
            input: list[str],
            model: str | None = None,
            **kwargs: object,
        ) -> litellm.EmbeddingResponse:
            del model, kwargs
            return litellm.EmbeddingResponse(
                data=[{"embedding": [0.1, 0.2, 0.3], "index": idx} for idx, _ in enumerate(input)]
            )

    dummy_router: Final = cast("litellm.Router", _FakeEmbeddingRouter())
    params: Final = LitellmParams(guardrail="semantic_guard", mode="pre_call")
    guardrail_cfg: Final = cast(
        Guardrail,
        {
            "guardrail_name": "semantic-default-routes-test",
            "litellm_params": params,
        },
    )
    callback: Final = init_semantic_guard(litellm_params=params, guardrail=guardrail_cfg, llm_router=dummy_router)
    try:
        assert callback.route_count > 0
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(callback)
