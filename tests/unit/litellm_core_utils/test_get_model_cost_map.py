"""
The Python host of the native model cost map: installing a document as ``litellm.model_cost``, the
``register_model`` overlay across reloads, and the lookups over the dict.
"""

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.constants import BEDROCK_CONVERSE_MODELS
from litellm.litellm_core_utils.fallback_generalizations import (
    get_fallback_generalization_rules,
    match_routing_generalization,
    set_fallback_generalizations,
)
from litellm.litellm_core_utils.get_model_cost_map import (
    AliasedCostEntry,
    GetModelCostMap,
    ModelCostMapReloaded,
    ModelCostMapReloadUnavailable,
    adopt_model_cost_map,
    fetch_registration_document,
    get_model_cost_map,
    get_model_cost_map_provenance,
    get_model_cost_map_source_info,
    git_blob_id,
    install_model_cost_map,
    load_model_cost_map_for_import,
    model_cost_inputs,
    refetch_model_cost_map,
    registration_rows,
)
from litellm.rust_bridge._rust import ModelCostMap, RustInstalled, RustRegistered
from litellm.utils import (
    catalog_with_runtime_registrations,
    get_model_cost_key,
    model_cost_registration_batch,
    runtime_model_cost_registrations,
)

FALLBACK_GENERALIZATIONS_KEY: Final = "fallback_generalizations"
_BUNDLED: Final = GetModelCostMap.read_local_model_cost_map_bytes()


def _marked_utf8(text: str) -> bytes:
    return b"\xef\xbb\xbf" + text.encode()


def _utf16(text: str) -> bytes:
    return text.encode("utf-16")


def _document_with(**rows: Mapping[str, object]) -> bytes:
    """The bundled document with some rows replaced, so it passes the integrity limits."""
    return json.dumps({**json.loads(_BUNDLED), **rows}).encode()


@pytest.fixture
def own_model_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restores the binding of ``litellm.model_cost`` after a test that installs a new table."""
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)


# ---------------------------------------------------------------------------
# The shipped document
# ---------------------------------------------------------------------------


def test_shipped_backup_carries_the_claude_routing_rules():
    """The bundled backup must ship the Claude routing rules so a fresh install
    (or an offline fallback) routes unknown Claude models without code changes.
    Bedrock-syntax ids must hit the bedrock rule before the bare-id Anthropic rule."""
    backup = GetModelCostMap.load_local_model_cost_map()
    rules = backup.get(FALLBACK_GENERALIZATIONS_KEY, {}).get("rules", [])
    names = [r.get("name") for r in rules]
    assert names.index("bedrock-claude-ids") < names.index("anthropic-claude-ids")

    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(rules)
        assert match_routing_generalization("claude-opus-4-9") == "anthropic"
        assert match_routing_generalization("global.anthropic.claude-opus-4-9") == "bedrock"
    finally:
        set_fallback_generalizations(previous)


def test_shipped_routing_rules_never_match_through_an_unrecognized_namespace():
    """Routing rules decide ``litellm_provider`` for otherwise-unknown ids, and the
    proxy's wildcard access check (``can_key_call_model`` with a ``bedrock/*`` key)
    trusts that inference: it rebuilds ``{provider}/{model}`` and matches it against
    the key's patterns. A routing pattern that matches as a substring lets
    ``bedrockz/anthropic.claude-...`` resolve to bedrock and slip through a
    ``bedrock/*`` key, so every shipped routing rule must anchor to the start of
    the name and never match an id carrying an unrecognized namespace prefix."""
    backup = GetModelCostMap.load_local_model_cost_map()
    rules = backup[FALLBACK_GENERALIZATIONS_KEY]["rules"]

    routing_rules = [r for r in rules if "litellm_provider" in r["model_info"]]
    assert routing_rules
    assert all(r["pattern"].startswith("^") for r in routing_rules)

    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(rules)
        for bedrock_id in [
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "anthropic.claude-v2:1",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "global.anthropic.claude-fable-5-20260120-v1:0",
        ]:
            assert match_routing_generalization(bedrock_id) == "bedrock", bedrock_id
        for namespaced in [
            "bedrockz/anthropic.claude-3-5-sonnet-20240620",
            "bedrockz/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "bedrockz/claude-3-5-sonnet-20240620",
        ]:
            assert match_routing_generalization(namespaced) is None, namespaced
    finally:
        set_fallback_generalizations(previous)


def test_shipped_backup_marks_claude_4_6_plus_adaptive_not_4_0():
    """Adaptive thinking is data, not code. The bundled backup must carry
    supports_adaptive_thinking on genuine Claude >= 4.6 entries (every provider
    route) and on the version-gated anthropic-claude-adaptive-thinking rule for
    unmapped future Claudes, while leaving the dated Claude 4.0 names
    ("...-4-20250514") unflagged so a date can never be mistaken for a 4.6+ minor
    version. The version-neutral claude-family-baseline capability rule must not flag
    it, so an unmapped sub-4.6 name resolves but stays non-adaptive. The adaptive rule
    carries only its delta; capability unioning stacks it onto the baseline, so the
    baseline block is never duplicated across rules and no rule needs ``extends``."""
    backup = GetModelCostMap.load_local_model_cost_map()

    rules = backup[FALLBACK_GENERALIZATIONS_KEY]["rules"]
    baseline_rule = next(r for r in rules if r.get("name") == "claude-family-baseline")
    adaptive_rule = next(r for r in rules if r.get("name") == "claude-adaptive-thinking")
    assert "supports_adaptive_thinking" not in baseline_rule["model_info"]
    assert "litellm_provider" not in baseline_rule["model_info"]
    assert adaptive_rule["model_info"] == {"supports_adaptive_thinking": True}
    assert all("extends" not in r for r in rules)

    for adaptive in [
        "anthropic.claude-opus-4-8",
        "vertex_ai/claude-opus-4-6@default",
        "us.anthropic.claude-sonnet-4-6",
        "azure_ai/claude-opus-4-7",
    ]:
        assert backup[adaptive]["supports_adaptive_thinking"] is True, adaptive

    for non_adaptive in [
        "us.anthropic.claude-opus-4-20250514-v1:0",
        "claude-opus-4-5",
    ]:
        assert "supports_adaptive_thinking" not in backup[non_adaptive], non_adaptive


# ---------------------------------------------------------------------------
# Runtime reload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"min_model_count": -1, "max_shrink_ratio": 0.5}, "min_model_count must be 0 or more, got -1"),
        ({"min_model_count": 0, "max_shrink_ratio": 1.5}, "max_shrink_ratio must be between 0 and 1, got 1.5"),
    ],
)
def test_integrity_limits_out_of_range_name_the_limit_and_value(limits: dict[str, float], message: str):
    with pytest.raises(ValueError, match=re.escape(message)):
        ModelCostMap.from_bundled(**limits)


# ---------------------------------------------------------------------------
# What litellm.model_cost promises
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("own_model_cost")
def test_model_cost_is_a_dict_that_reflects_each_install():
    first_body: Final = _document_with(**{"lit-first": {"litellm_provider": "openai"}})
    second_body: Final = _document_with(**{"lit-second": {"litellm_provider": "openai"}})

    install_model_cost_map(first_body)
    first: Final = litellm.model_cost
    install_model_cost_map(second_body)

    assert type(litellm.model_cost) is dict
    assert litellm.model_cost is not first
    assert "lit-second" in litellm.model_cost
    assert "lit-first" not in litellm.model_cost


@pytest.mark.usefixtures("own_model_cost")
def test_registrations_survive_a_reload_in_call_order():
    litellm.register_model(
        {"lit-registered": {"litellm_provider": "openai", "input_cost_per_token": 1, "mode": "chat"}}
    )
    litellm.register_model({"lit-registered": {"input_cost_per_token": 2, "output_cost_per_token": 3}})

    install_model_cost_map(_BUNDLED)

    assert litellm.model_cost["lit-registered"]["input_cost_per_token"] == 2
    assert litellm.model_cost["lit-registered"]["output_cost_per_token"] == 3
    assert litellm.model_cost["lit-registered"]["mode"] == "chat"
    assert litellm.get_model_info("lit-registered")["input_cost_per_token"] == 2


@pytest.mark.usefixtures("own_model_cost")
def test_the_latest_registration_of_a_row_wins_in_the_registered_catalog_and_after_a_reload():
    litellm.register_model({"gpt-4o": {"input_cost_per_token": 1.0}})
    litellm.register_model({"openai/gpt-4o": {"input_cost_per_token": 2.0}})
    assert catalog_with_runtime_registrations()["gpt-4o"]["input_cost_per_token"] == 2.0

    litellm.register_model({"gpt-4o": {"input_cost_per_token": 3.0}})
    install_model_cost_map(_BUNDLED)

    assert litellm.model_cost["gpt-4o"]["input_cost_per_token"] == 3.0
    assert catalog_with_runtime_registrations()["gpt-4o"]["input_cost_per_token"] == 3.0


@pytest.mark.usefixtures("own_model_cost")
def test_a_registration_moves_to_the_row_a_reload_adds_for_it():
    litellm.register_model({"openai/lit-arrives": {"litellm_provider": "openai", "input_cost_per_token": 5.0}})

    install_model_cost_map(_document_with(**{"lit-arrives": {"litellm_provider": "openai", "mode": "chat"}}))

    assert litellm.model_cost["lit-arrives"]["input_cost_per_token"] == 5.0
    assert catalog_with_runtime_registrations()["lit-arrives"]["input_cost_per_token"] == 5.0


@pytest.mark.usefixtures("own_model_cost")
def test_a_reload_counts_the_rows_it_serves_and_not_the_registrations():
    litellm.register_model({"lit-only-registered": {"litellm_provider": "openai", "mode": "chat"}})

    result: Final = install_model_cost_map(_BUNDLED)

    assert isinstance(result, ModelCostMapReloaded)
    assert result.model_count == len(GetModelCostMap.loaded_model_cost_map()) == len(litellm.model_cost) - 1


@pytest.mark.usefixtures("own_model_cost")
def test_a_reload_adds_the_models_it_serves_to_the_provider_sets():
    install_model_cost_map(_document_with(**{"lit-reloaded-chat": {"litellm_provider": "openai", "mode": "chat"}}))

    assert "lit-reloaded-chat" in litellm.models_by_provider["openai"]


def _known_as_openai(model: str) -> tuple[bool, bool, bool, str]:
    return (
        model in litellm.open_ai_chat_completion_models,
        model in litellm.models_by_provider["openai"],
        model in litellm.model_list_set,
        litellm.get_llm_provider(f"azure_ai/{model}", api_base="http://127.0.0.1:1")[1],
    )


class _WatchedModels(set[str]):  # mutable-ok: stands in for a live provider set
    """A provider set that remembers the names removed from it, and calls ``before_removing`` at the moment another
    thread could still read or register them."""

    def __init__(self, names: Iterable[str], before_removing: Callable[[frozenset[str]], None]) -> None:
        super().__init__(names)
        self.taken_out: frozenset[str] = frozenset()
        self._before_removing: Final = before_removing

    def difference_update(self, *others: Iterable[str]) -> None:
        leaving: Final = frozenset(self.intersection(frozenset[str]().union(*others)))
        self.taken_out = self.taken_out | leaving
        self._before_removing(leaving)
        super().difference_update(*others)


def _nothing_happens(_leaving: frozenset[str]) -> None:
    return None


@pytest.fixture
def watch_the_openai_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., _WatchedModels]]:
    """Swaps the live OpenAI model set for a watched copy, and writes what became of it back when the test ends."""
    live: Final = litellm.open_ai_chat_completion_models

    def watch(before_removing: Callable[[frozenset[str]], None] = _nothing_happens) -> _WatchedModels:
        watched: Final = _WatchedModels(litellm.open_ai_chat_completion_models, before_removing)
        monkeypatch.setattr(litellm, "open_ai_chat_completion_models", watched)
        return watched

    yield watch
    live.intersection_update(litellm.open_ai_chat_completion_models)
    live.update(litellm.open_ai_chat_completion_models)


@pytest.fixture
def forget_the_models_it_adds() -> Iterator[None]:
    """Forgets the names a test registers once it ends, so they keep no name in the sets through a later test's
    reload."""
    added: Final = litellm._ProviderModelSources.added
    before: Final = {listing: frozenset(names) for listing, names in added.items()}
    yield
    for listing, names in before.items():
        added[listing].intersection_update(names)


@pytest.mark.usefixtures("own_model_cost")
def test_a_reload_retires_the_models_only_the_previous_map_served(
    watch_the_openai_models: Callable[..., _WatchedModels],
):
    serving: Final = _document_with(
        **{
            "lit-dropped-chat": {"litellm_provider": "openai", "mode": "chat"},
            "lit-dropped-embedding": {"litellm_provider": "vertex_ai-embedding-models", "mode": "embedding"},
        }
    )
    install_model_cost_map(serving)
    openai_models: Final = watch_the_openai_models()
    install_model_cost_map(serving)
    assert "lit-dropped-chat" not in openai_models.taken_out
    assert _known_as_openai("lit-dropped-chat") == (True, True, True, "azure")
    assert "lit-dropped-embedding" in litellm.all_embedding_models

    install_model_cost_map(_BUNDLED)

    assert _known_as_openai("lit-dropped-chat") == (False, False, False, "azure_ai")
    assert "lit-dropped-embedding" not in litellm.all_embedding_models


@pytest.mark.parametrize("registered_first", [True, False])
@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_a_reload_keeps_a_registered_model_the_new_map_lacks(
    registered_first: bool, watch_the_openai_models: Callable[..., _WatchedModels]
):
    row: Final = {"litellm_provider": "openai", "mode": "chat"}
    if registered_first:
        litellm.register_model({"lit-registered-chat": row})
    install_model_cost_map(_document_with(**{"lit-registered-chat": row}))
    if not registered_first:
        litellm.register_model({"lit-registered-chat": row})
    litellm.register_model({"lit-registered-later": row})

    openai_models: Final = watch_the_openai_models()

    install_model_cost_map(_BUNDLED)

    assert "lit-registered-chat" not in openai_models.taken_out
    assert _known_as_openai("lit-registered-chat") == (True, True, True, "azure")


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_a_reload_keeps_a_model_registered_while_it_takes_that_model_out(
    watch_the_openai_models: Callable[..., _WatchedModels],
):
    row: Final = {"litellm_provider": "openai", "mode": "chat"}

    def register_it(leaving: frozenset[str]) -> None:
        if "lit-registered-mid-install" in leaving:
            litellm.register_model({"lit-registered-mid-install": row})

    install_model_cost_map(_document_with(**{"lit-registered-mid-install": row}))

    watch_the_openai_models(before_removing=register_it)

    install_model_cost_map(_BUNDLED)

    assert _known_as_openai("lit-registered-mid-install") == (True, True, True, "azure")


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_a_reload_retires_a_registered_model_the_new_map_marks_as_retired():
    row: Final = {"litellm_provider": "together_ai", "mode": "chat"}
    install_model_cost_map(_document_with(**{"lit-registered-then-retired": row}))
    litellm.register_model({"lit-registered-then-retired": row})
    try:
        assert "lit-registered-then-retired" in litellm.together_ai_models

        install_model_cost_map(
            _document_with(**{"lit-registered-then-retired": {**row, "deprecation_date": "2000-01-01"}})
        )

        assert "lit-registered-then-retired" not in litellm.together_ai_models
    finally:
        install_model_cost_map(_BUNDLED)


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_a_reload_keeps_every_model_registered_from_several_threads_at_once():
    row: Final = {"litellm_provider": "openai", "mode": "chat"}
    registering_threads: Final = 8
    names: Final = tuple(f"lit-registered-at-once-{number}" for number in range(registering_threads * 25))
    install_model_cost_map(_document_with(**dict.fromkeys(names, row)))
    start: Final = threading.Barrier(registering_threads)

    def register(mine: tuple[str, ...]) -> None:
        start.wait()
        for name in mine:
            litellm.register_model({name: row})

    threads: Final = tuple(
        threading.Thread(target=register, args=(names[first::registering_threads],))
        for first in range(registering_threads)
    )
    switch_interval: Final = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(switch_interval)

    install_model_cost_map(_BUNDLED)

    assert frozenset(names) - litellm.open_ai_chat_completion_models == frozenset()


@pytest.mark.usefixtures("own_model_cost")
def test_a_reload_keeps_a_model_litellm_ships_in_code_when_the_new_map_lacks_its_row():
    bundled: Final[Mapping[str, Mapping[str, object]]] = json.loads(_BUNDLED)
    shipped: Final = next(
        name for name in BEDROCK_CONVERSE_MODELS if bundled.get(name, {}).get("litellm_provider") == "bedrock_converse"
    )
    try:
        install_model_cost_map(json.dumps({key: row for key, row in bundled.items() if key != shipped}).encode())

        assert shipped not in litellm.model_cost
        assert shipped in litellm.bedrock_converse_models
    finally:
        install_model_cost_map(_BUNDLED)


@pytest.mark.usefixtures("own_model_cost")
def test_a_reload_repeats_the_cache_pricing_warning_for_a_registration_no_catalog_row_matches(
    caplog: pytest.LogCaptureFixture,
):
    litellm.register_model({"lit-unmatched": {"litellm_provider": "openai", "input_cost_per_token": 1e-06}})
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=litellm.verbose_logger.name):
        install_model_cost_map(_BUNDLED)

    assert any(
        "lit-unmatched" in record.message and "cache_creation_input_token_cost" in record.message
        for record in caplog.records
    ), caplog.text


@pytest.mark.usefixtures("own_model_cost")
def test_a_registration_that_does_not_persist_is_gone_after_a_reload():
    litellm.register_model(
        {"lit-request-scoped": {"litellm_provider": "openai", "input_cost_per_token": 1}}, persist_across_reloads=False
    )
    assert "lit-request-scoped" in litellm.model_cost

    install_model_cost_map(_BUNDLED)

    assert "lit-request-scoped" not in litellm.model_cost


@pytest.mark.usefixtures("own_model_cost")
def test_a_registration_wins_the_fields_it_shares_with_a_request_scoped_row_after_a_reload():
    litellm.register_model({"gpt-4o": {"input_cost_per_token": 7.0}})
    litellm.register_model(
        {"gpt-4o": {"input_cost_per_token": 9.0, "output_cost_per_token": 8.0}}, persist_across_reloads=False
    )

    install_model_cost_map(_BUNDLED)

    assert litellm.model_cost["gpt-4o"]["input_cost_per_token"] == 7.0
    assert (
        litellm.model_cost["gpt-4o"]["output_cost_per_token"] == json.loads(_BUNDLED)["gpt-4o"]["output_cost_per_token"]
    )


@pytest.mark.usefixtures("own_model_cost")
def test_a_rejected_document_changes_nothing():
    installed: Final = litellm.model_cost
    rows: Final = dict(installed)
    provenance: Final = get_model_cost_map_provenance()

    result: Final = install_model_cost_map(json.dumps({"only": {"litellm_provider": "openai"}}).encode())

    assert isinstance(result, ModelCostMapReloadUnavailable)
    assert litellm.model_cost is installed
    assert litellm.model_cost == rows
    assert get_model_cost_map_provenance() == provenance


@pytest.mark.usefixtures("own_model_cost")
def test_a_reader_iterating_the_old_table_finishes_while_another_thread_installs():
    old: Final = litellm.model_cost
    installer: Final = threading.Thread(target=install_model_cost_map, args=(_BUNDLED,))
    walked: Final = iter(old.items())
    first: Final = next(walked)
    installer.start()
    installer.join()

    assert len((first, *walked)) == len(old)
    assert litellm.model_cost is not old


@pytest.mark.usefixtures("own_model_cost")
def test_get_model_info_follows_a_reload_and_a_registration():
    litellm.get_model_info("gpt-4o")
    install_model_cost_map(_document_with(**{"gpt-4o": {"litellm_provider": "openai", "input_cost_per_token": 0.5}}))
    assert litellm.get_model_info("gpt-4o")["input_cost_per_token"] == 0.5

    litellm.register_model({"gpt-4o": {"input_cost_per_token": 0.25}})
    assert litellm.get_model_info("gpt-4o")["input_cost_per_token"] == 0.25


@pytest.mark.usefixtures("own_model_cost")
def test_the_registered_catalog_reads_the_document_under_registrations_and_never_request_scoped_rows():
    litellm.register_model({"lit-kept": {"litellm_provider": "openai", "input_cost_per_token": 1}})
    litellm.register_model({"lit-request-row": {"litellm_provider": "openai"}}, persist_across_reloads=False)

    for _ in range(2):
        catalog = catalog_with_runtime_registrations()
        assert catalog["lit-kept"]["input_cost_per_token"] == 1
        assert "lit-request-row" not in catalog
        assert catalog["gpt-4o"] == GetModelCostMap.loaded_model_cost_map()["gpt-4o"]
        install_model_cost_map(_BUNDLED)


@pytest.mark.usefixtures("own_model_cost")
def test_the_loaded_catalog_follows_installs_and_ignores_registrations():
    install_model_cost_map(_document_with(**{"lit-loaded": {"litellm_provider": "openai", "lit_field": 1}}))
    litellm.register_model({"lit-loaded": {"input_cost_per_token": 5}})

    assert GetModelCostMap.loaded_model_cost_map()["lit-loaded"] == {"litellm_provider": "openai", "lit_field": 1}
    assert "lit_field" in GetModelCostMap.loaded_model_cost_map_fields()

    install_model_cost_map(_document_with(**{"lit-loaded": {"litellm_provider": "openai", "lit_other_field": 2}}))

    assert GetModelCostMap.loaded_model_cost_map()["lit-loaded"] == {"litellm_provider": "openai", "lit_other_field": 2}
    assert "lit_field" not in GetModelCostMap.loaded_model_cost_map_fields()
    assert "lit_other_field" in GetModelCostMap.loaded_model_cost_map_fields()


@pytest.mark.usefixtures("own_model_cost")
@pytest.mark.parametrize("add_to_provider_model_sets", [True, False])
def test_register_model_adds_names_to_the_provider_sets_only_when_asked_and_a_reload_keeps_it_so(
    add_to_provider_model_sets: bool,
):
    chat_model: Final = f"lit-registered-chat-{add_to_provider_model_sets}".lower()
    litellm.register_model(
        {
            "openrouter/lit-vendor/lit-model": {"litellm_provider": "openrouter", "mode": "chat"},
            chat_model: {"litellm_provider": "openai", "mode": "chat"},
        },
        add_to_provider_model_sets=add_to_provider_model_sets,
    )
    install_model_cost_map(_BUNDLED)

    assert ("lit-vendor/lit-model" in litellm.openrouter_models) is add_to_provider_model_sets
    assert (chat_model in litellm.models_by_provider["openai"]) is add_to_provider_model_sets


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_registering_a_model_the_installed_map_already_lists_keeps_it_through_a_reload_that_drops_it():
    listed: Final = {"lit-listed-then-registered": {"litellm_provider": "openai", "mode": "chat"}}
    install_model_cost_map(_document_with(**listed))
    litellm.register_model(listed)

    install_model_cost_map(_BUNDLED)

    assert _known_as_openai("lit-listed-then-registered")[:3] == (True, True, True)


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_registering_a_model_added_to_a_provider_set_by_hand_lists_it():
    litellm.add_known_models({})
    litellm.open_ai_chat_completion_models.add("lit-added-by-hand")
    try:
        litellm.register_model({"lit-added-by-hand": {"litellm_provider": "openai", "mode": "chat"}})

        assert _known_as_openai("lit-added-by-hand")[:3] == (True, True, True)
    finally:
        litellm.open_ai_chat_completion_models.discard("lit-added-by-hand")
        litellm.add_known_models({})


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
@pytest.mark.parametrize("registered", ["gpt-4o", "lit-registered-after-the-swap"])
def test_a_registration_finds_a_key_swapped_in_by_hand_without_moving_the_last_key(registered: str):
    install_model_cost_map(_BUNDLED)
    removed, *_, last = litellm.model_cost
    assert get_model_cost_key(removed.upper()) == removed
    del litellm.model_cost[removed]
    last_row: Final = litellm.model_cost.pop(last)
    litellm.model_cost["Lit-Swapped-In-By-Hand"] = {"litellm_provider": "openai", "mode": "chat"}
    litellm.model_cost[last] = last_row

    litellm.register_model({registered: {"litellm_provider": "openai", "mode": "chat"}})

    assert get_model_cost_key("lit-swapped-in-by-hand") == "Lit-Swapped-In-By-Hand"


def _swap_a_key_in_by_hand(swapped_in: str) -> None:
    """Replaces the first key with ``swapped_in``, keeping the dict's length and last key."""
    removed, *_, last = litellm.model_cost
    del litellm.model_cost[removed]
    last_row: Final = litellm.model_cost.pop(last)
    litellm.model_cost[swapped_in] = {"litellm_provider": "openai", "mode": "chat"}
    litellm.model_cost[last] = last_row


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_only_the_first_registration_of_a_batch_drops_the_name_index():
    install_model_cost_map(_BUNDLED)
    first, *_ = litellm.model_cost
    assert get_model_cost_key(first.upper()) == first
    _swap_a_key_in_by_hand("Lit-Swapped-Before-The-Batch")

    with model_cost_registration_batch():
        litellm.register_model({"lit-registered-first-in-the-batch": {"litellm_provider": "openai", "mode": "chat"}})
        assert get_model_cost_key("lit-swapped-before-the-batch") == "Lit-Swapped-Before-The-Batch"
        _swap_a_key_in_by_hand("Lit-Swapped-Inside-The-Batch")
        litellm.register_model({"lit-registered-second-in-the-batch": {"litellm_provider": "openai", "mode": "chat"}})
        assert get_model_cost_key("LIT-REGISTERED-SECOND-IN-THE-BATCH") == "lit-registered-second-in-the-batch"
        assert get_model_cost_key("lit-swapped-inside-the-batch") is None

    litellm.register_model({"lit-registered-after-the-batch": {"litellm_provider": "openai", "mode": "chat"}})
    assert get_model_cost_key("lit-swapped-inside-the-batch") == "Lit-Swapped-Inside-The-Batch"


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_a_batch_that_registers_nothing_keeps_the_name_index():
    install_model_cost_map(_BUNDLED)
    first, *_ = litellm.model_cost
    assert get_model_cost_key(first.upper()) == first
    _swap_a_key_in_by_hand("Lit-Swapped-Before-The-Batch")

    with model_cost_registration_batch():
        pass

    assert get_model_cost_key("lit-swapped-before-the-batch") is None


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds")
def test_an_empty_registration_in_a_batch_leaves_the_drop_to_the_first_one_with_entries():
    install_model_cost_map(_BUNDLED)
    first, *_ = litellm.model_cost
    assert get_model_cost_key(first.upper()) == first
    _swap_a_key_in_by_hand("Lit-Swapped-Before-The-Batch")

    with model_cost_registration_batch():
        litellm.register_model({})
        litellm.register_model({"lit-registered-in-the-batch": {"litellm_provider": "openai", "mode": "chat"}})
        assert get_model_cost_key("lit-swapped-before-the-batch") == "Lit-Swapped-Before-The-Batch"


@pytest.mark.usefixtures("own_model_cost")
def test_install_hands_the_fallback_rules_to_the_generalization_lookup():
    rules: Final = [{"name": "lit-rule", "pattern": "^lit-family-", "model_info": {"litellm_provider": "openai"}}]
    previous: Final = list(get_fallback_generalization_rules())
    try:
        install_model_cost_map(_document_with(**{FALLBACK_GENERALIZATIONS_KEY: {"rules": rules}}))
        assert match_routing_generalization("lit-family-1") == "openai"
        assert FALLBACK_GENERALIZATIONS_KEY not in litellm.model_cost
    finally:
        set_fallback_generalizations(previous)


@pytest.mark.usefixtures("own_model_cost")
@pytest.mark.parametrize("value", ["mirrored 2026-11-30", None, [1, 2], 5], ids=["string", "null", "list", "number"])
def test_a_document_with_a_top_level_value_that_is_not_a_row_changes_nothing(value: object):
    installed: Final = litellm.model_cost
    price: Final = installed["gpt-4o"]["input_cost_per_token"]
    provenance: Final = get_model_cost_map_provenance()
    body: Final = json.dumps(
        {
            **json.loads(_BUNDLED),
            "gpt-4o": {"litellm_provider": "openai", "input_cost_per_token": 0.5},
            "_comment": value,
        }
    ).encode()

    result: Final = install_model_cost_map(body)

    assert isinstance(result, ModelCostMapReloadUnavailable)
    assert "_comment" in result.reason
    assert litellm.model_cost is installed
    assert litellm.model_cost["gpt-4o"]["input_cost_per_token"] == price
    assert get_model_cost_map_provenance() == provenance


@pytest.mark.usefixtures("own_model_cost")
@pytest.mark.parametrize(
    "encode",
    [_marked_utf8, _utf16],
    ids=["utf-8-byte-order-mark", "utf-16"],
)
def test_a_document_that_starts_with_a_byte_order_mark_installs(encode: Callable[[str], bytes]):
    row: Final = {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.5}

    result: Final = install_model_cost_map(encode(_document_with(**{"lit-marked": row}).decode()))

    assert isinstance(result, ModelCostMapReloaded)
    assert litellm.model_cost["lit-marked"] == row


@pytest.mark.parametrize("encode", [str.encode, _marked_utf8, _utf16], ids=["utf-8", "utf-8-byte-order-mark", "utf-16"])
def test_a_registration_document_reads_as_its_rows_without_the_rules_block(encode: Callable[[str], bytes]):
    row: Final = {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 4e-06}

    rows: Final = registration_rows(encode(json.dumps({"lit-url-model": row, FALLBACK_GENERALIZATIONS_KEY: {}})))

    assert rows == {"lit-url-model": row}


@pytest.mark.parametrize(
    "body", [b"not json", b"[1, 2]", b'{"lit-url-model": "not a row"}'], ids=["text", "list", "row"]
)
def test_a_registration_document_that_is_not_an_object_of_rows_is_a_value_error(body: bytes):
    with pytest.raises(ValueError):  # noqa: PT011  # the message is json's or pydantic's, only the type is ours
        registration_rows(body)


def test_register_model_from_a_url_fetches_nothing_in_offline_mode(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        document: Final = fetch_registration_document("http://127.0.0.1:9/cost.json")

    assert document is None
    assert "did not fetch http://127.0.0.1:9/cost.json because LITELLM_OFFLINE_MODE is set" in caplog.text


def test_register_model_from_a_file_url_reads_the_file_in_offline_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")
    row: Final = {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 4e-06}
    path: Final = tmp_path / "models.json"
    path.write_text(json.dumps({"lit-file-model": row}))

    document: Final = fetch_registration_document(path.as_uri())

    assert document == {"lit-file-model": row}


@pytest.fixture
def cost_map_url_honored(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    monkeypatch.delenv("LITELLM_OFFLINE_MODE", raising=False)
    yield
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    _ = get_model_cost_map(url="")


@pytest.mark.usefixtures("cost_map_url_honored")
@pytest.mark.parametrize("offline_mode", ["", "true"], ids=["online", "offline-mode"])
def test_a_file_url_loads_the_file_and_reports_its_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_mode: str
):
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", offline_mode)
    body: Final = _document_with(
        **{"lit-pinned": {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 9e-08}}
    )
    path: Final = tmp_path / "pinned map.json"
    path.write_bytes(body)

    rows: Final = get_model_cost_map(path.as_uri())

    assert rows["lit-pinned"]["input_cost_per_token"] == 9e-08
    source: Final = get_model_cost_map_source_info()
    assert (source["source"], source["url"], source["fallback_reason"], source["source_revision"]) == (
        "remote",
        path.as_uri(),
        None,
        git_blob_id(body),
    )


@pytest.mark.usefixtures("cost_map_url_honored")
def test_the_import_returns_a_file_url_map_without_waiting_for_a_background_refresh(tmp_path: Path):
    body: Final = _document_with(**{"lit-at-import": {"litellm_provider": "openai", "mode": "chat"}})
    path: Final = tmp_path / "map.json"
    path.write_bytes(body)

    rows: Final = load_model_cost_map_for_import(path.as_uri())

    assert "lit-at-import" in rows
    assert get_model_cost_map_source_info()["source"] == "remote"


@pytest.mark.usefixtures("cost_map_url_honored")
def test_the_import_gives_up_on_a_local_file_that_never_returns_within_a_second(tmp_path: Path):
    fifo: Final = tmp_path / "map.json"
    os.mkfifo(fifo)

    started: Final = time.monotonic()
    rows: Final = load_model_cost_map_for_import(fifo.as_uri())
    elapsed: Final = time.monotonic() - started
    os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))

    source: Final = get_model_cost_map_source_info()
    assert elapsed < 3, f"the import waited {elapsed:.1f}s on the file"
    assert (source["source"], source["url"], source["source_revision"]) == (
        "local",
        fifo.as_uri(),
        git_blob_id(_BUNDLED),
    )
    assert str(source["fallback_reason"]).endswith("could not read the cost map file: timed out"), source[
        "fallback_reason"
    ]
    assert rows.keys() == json.loads(_BUNDLED).keys() - {FALLBACK_GENERALIZATIONS_KEY}


@pytest.mark.usefixtures("cost_map_url_honored")
@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (None, "Remote fetch failed: error fetching {url}: could not read the cost map file: "),
        (b"not json", "Remote fetch failed: invalid JSON from {url}: "),
        (
            b'{"lit-only": {"litellm_provider": "openai"}}',
            "Cost map file failed integrity validation (catalog: has 1 models, ",
        ),
    ],
    ids=["missing", "invalid-json", "too-few-models"],
)
def test_a_file_url_that_does_not_load_falls_back_to_the_bundled_map(tmp_path: Path, body: bytes | None, reason: str):
    path: Final = tmp_path / "map.json"
    if body is not None:
        path.write_bytes(body)

    rows: Final = get_model_cost_map(path.as_uri())

    source: Final = get_model_cost_map_source_info()
    assert (source["source"], source["url"], source["source_revision"]) == (
        "local",
        path.as_uri(),
        git_blob_id(_BUNDLED),
    )
    assert str(source["fallback_reason"]).startswith(reason.format(url=path.as_uri())), source["fallback_reason"]
    assert "lit-only" not in rows


@pytest.mark.usefixtures("own_model_cost", "forget_the_models_it_adds", "cost_map_url_honored")
def test_a_reload_from_a_file_url_serves_the_file_and_keeps_the_map_once_it_is_gone(tmp_path: Path):
    body: Final = _document_with(**{"lit-reloaded": {"litellm_provider": "openai", "mode": "chat"}})
    path: Final = tmp_path / "map.json"
    path.write_bytes(body)

    reloaded: Final = asyncio.run(refetch_model_cost_map(path.as_uri()))
    path.unlink()
    kept: Final = asyncio.run(refetch_model_cost_map(path.as_uri()))

    assert isinstance(reloaded, ModelCostMapReloaded)
    assert reloaded.revision == git_blob_id(body)
    assert isinstance(kept, ModelCostMapReloadUnavailable)
    assert kept.reason.startswith(f"error fetching {path.as_uri()}: could not read the cost map file: "), kept.reason
    assert "lit-reloaded" in litellm.model_cost
    assert get_model_cost_map_provenance()["source_revision"] == git_blob_id(body)


@pytest.mark.usefixtures("own_model_cost")
def test_git_blob_id_is_the_revision_an_install_records():
    body: Final = _document_with(**{"lit-revision": {"litellm_provider": "openai", "mode": "chat"}})

    install_model_cost_map(body)

    assert git_blob_id(body) == get_model_cost_map_provenance()["source_revision"]


@pytest.mark.usefixtures("own_model_cost")
def test_alias_names_share_one_entry_after_an_install_and_a_registration():
    install_model_cost_map(
        _document_with(**{"lit-owner": {"litellm_provider": "openai", "mode": "chat", "aliases": ["lit-alias"]}})
    )
    assert litellm.model_cost["lit-alias"] is litellm.model_cost["lit-owner"]

    litellm.register_model({"lit-alias": {"input_cost_per_token": 3e-06}})

    entry: Final = litellm.model_cost["lit-owner"]
    assert litellm.model_cost["lit-alias"] is entry
    assert isinstance(entry, AliasedCostEntry)
    assert entry.registered_fields == frozenset({"input_cost_per_token"})
    assert runtime_model_cost_registrations("lit-owner", "openai") == (("lit-owner", {"input_cost_per_token": 3e-06}),)

    litellm.register_model({"lit-owner": {"output_cost_per_token": 4e-06}})

    assert runtime_model_cost_registrations("lit-owner", "openai") == (
        ("lit-owner", {"input_cost_per_token": 3e-06, "output_cost_per_token": 4e-06}),
    )


def test_without_registrations_the_registered_catalog_is_the_loaded_catalog():
    catalog: Final = catalog_with_runtime_registrations()

    assert {key: dict(row) for key, row in catalog.items()} == {
        key: dict(row) for key, row in GetModelCostMap.loaded_model_cost_map().items()
    }


# ---------------------------------------------------------------------------
# A second instance over a dict of its own
# ---------------------------------------------------------------------------


def _own_instance(document: Mapping[str, Mapping[str, object]]) -> tuple[ModelCostMap, dict]:
    instance: Final = ModelCostMap.from_bundled(0, 0.0)
    installed: Final = instance.install(json.dumps(document).encode())
    assert isinstance(installed, RustInstalled)
    return instance, installed.rows


def test_alias_of_rows_are_served_as_their_target_and_dangling_ones_are_dropped():
    _, rows = _own_instance(
        {
            "real": {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-6},
            "other": {"litellm_provider": "openai", "mode": "chat", "aliases": ["twin-latest"]},
            "real-latest": {"alias_of": "real"},
            "twin-latest": {"alias_of": "real"},
            "ghost-latest": {"alias_of": "ghost"},
            "chain-latest": {"alias_of": "real-latest"},
            "listed-latest": {"alias_of": "missing", "aliases": ["extra"]},
        }
    )

    assert rows["real-latest"] is rows["real"]
    assert "alias_of" not in rows["real"]
    assert set(rows) == {"real", "other", "real-latest", "twin-latest"}
    assert rows["twin-latest"] is rows["other"]


def test_an_instance_writes_only_the_published_dict_it_is_handed(monkeypatch: pytest.MonkeyPatch):
    instance, rows = _own_instance({"lit-own": {"litellm_provider": "openai", "mode": "chat"}})
    previous: Final = litellm.model_cost
    monkeypatch.setattr(litellm, "model_cost", rows)

    written: Final = instance.register(rows, {"lit-own-new": {"litellm_provider": "openai"}}, True)

    assert isinstance(written, RustRegistered)
    assert "lit-own-new" in rows
    assert "lit-own-new" not in previous
    assert instance.find_key(rows, "LIT-OWN-NEW") == "lit-own-new"


def test_the_name_index_is_a_cache():
    instance, rows = _own_instance(
        {
            "lit-a": {"litellm_provider": "p1"},
            "LIT-B": {"litellm_provider": "p2"},
            "lit-c": {"litellm_provider": "p1"},
        }
    )

    def queries() -> tuple[list[str | None], list[list[str]]]:
        return (
            [instance.find_key(rows, name) for name in ("LIT-A", "lit-b", "missing")],
            [instance.keys_in(rows, provider) for provider in ("p1", "p2", "p3")],
        )

    before: Final = queries()
    instance.invalidate()

    assert queries() == before
    assert before == (["lit-a", "LIT-B", None], [["lit-a", "lit-c"], ["LIT-B"], []])


def test_a_key_written_straight_to_the_dict_is_found_until_the_next_install():
    instance, rows = _own_instance({"lit-a": {"litellm_provider": "p"}})
    rows.setdefault("Lit-Direct", {"litellm_provider": "p"})
    assert instance.find_key(rows, "lit-direct") == "Lit-Direct"

    reinstalled: Final = instance.install(json.dumps({"lit-a": {"litellm_provider": "p"}}).encode())
    assert isinstance(reinstalled, RustInstalled)
    assert instance.find_key(reinstalled.rows, "lit-direct") is None


def test_a_key_swapped_in_for_a_popped_one_replaces_it_in_lookups():
    instance, rows = _own_instance({"lit-a": {"litellm_provider": "p"}, "Lit-Gone": {"litellm_provider": "p"}})
    assert instance.find_key(rows, "lit-gone") == "Lit-Gone"
    rows.pop("Lit-Gone")
    rows["Lit-New"] = {"litellm_provider": "p"}

    assert instance.find_key(rows, "lit-new") == "Lit-New"
    assert instance.find_key(rows, "lit-gone") is None


def test_a_rebound_dict_is_what_lookups_read_next():
    instance, rows = _own_instance({"lit-a": {"litellm_provider": "p"}})
    rebound: Final = {"Lit-Rebound": {"litellm_provider": "p"}}

    assert instance.find_key(rows, "lit-rebound") is None
    assert instance.find_key(rebound, "lit-rebound") == "Lit-Rebound"


def test_case_insensitive_lookups_go_through_the_live_dict(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, "Lit-Mixed-Case": {"litellm_provider": "p"}})

    assert get_model_cost_key("GPT-4O") == "gpt-4o"
    assert get_model_cost_key("lit-mixed-case") == "Lit-Mixed-Case"
    assert get_model_cost_key("lit-unknown") is None


def test_main_cost_map_names_downstream_code_calls_stay_callable_with_their_main_signatures():
    # Not an API we would design today. Downstream open source SDK code calls these names from main directly, so
    # removing one breaks it. Their behavior is pinned in tests/integration/sdk/test_model_cost_sdk.py
    import inspect

    from litellm.litellm_core_utils import get_model_cost_map as cost_map_module
    from litellm.litellm_core_utils.get_model_cost_map import AliasedCostEntry, GetModelCostMap, ModelCostMapReloaded

    assert litellm.utils._model_cost_lowercase_map is None
    generation: Final = litellm.utils.get_model_cost_mutation_generation()
    litellm.utils._invalidate_model_cost_lowercase_map()
    assert litellm.utils.get_model_cost_mutation_generation() > generation
    for cached in (
        litellm.utils._cached_get_model_info,
        litellm.utils._cached_get_model_info_helper,
        litellm.utils.cached_cost_map_key,
        litellm.get_model_info,
    ):
        cached.cache_clear()
        assert cached.cache_info().currsize == 0
    assert litellm.utils._cached_get_model_info("gpt-4o")["key"] == "gpt-4o"
    assert GetModelCostMap.get_backup_model_count() == GetModelCostMap._get_backup_model_count() > 0
    assert GetModelCostMap.validate_model_cost_map(fetched_map={}, backup_model_count=1) is False
    assert GetModelCostMap.validate_model_cost_map(
        fetched_map=GetModelCostMap.load_local_model_cost_map(),
        backup_model_count=GetModelCostMap.get_backup_model_count(),
    )
    for function, arguments in (
        (cost_map_module.refetch_model_cost_map, {"url": "u", "timeout": 5, "max_attempts": 1, "client": None}),
        (cost_map_module.get_model_cost_map, {"url": "u", "timeout": 5, "max_attempts": 1, "sleep": None, "rng": None}),
        (cost_map_module.adopt_model_cost_map, {"new_model_cost_map": {}}),
        (cost_map_module._finalize_model_cost_map, {"model_cost": {}}),
    ):
        inspect.signature(function).bind(**arguments)
    assert {"model_cost_map", "revision", "etag"} <= set(dir(ModelCostMapReloaded))
    assert issubclass(AliasedCostEntry, dict)


@pytest.mark.usefixtures("own_model_cost")
def test_main_cost_map_helpers_keep_their_side_effects(monkeypatch: pytest.MonkeyPatch):
    from litellm.litellm_core_utils.get_model_cost_map import (
        _finalize_model_cost_map,  # pyright: ignore[reportPrivateUsage]  # downstream code calls main's finalizer
    )

    document: Final = json.loads(_BUNDLED)
    assert FALLBACK_GENERALIZATIONS_KEY in document

    rows: Final = _finalize_model_cost_map(document)

    assert FALLBACK_GENERALIZATIONS_KEY not in document
    assert FALLBACK_GENERALIZATIONS_KEY not in rows
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    with pytest.warns(DeprecationWarning, match="ignored"):
        asyncio.run(refetch_model_cost_map(url="http://127.0.0.1:9/unused.json", sleep=asyncio.sleep))


def test_catalog_model_info_is_built_once_per_model_across_a_listing_wider_than_the_default_lru_cache():
    from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE

    models: Final = tuple(
        name for name, entry in litellm.model_cost.items() if entry.get("litellm_provider") == "openai"
    )[: DEFAULT_MAX_LRU_CACHE_SIZE + 1]
    assert len(models) == DEFAULT_MAX_LRU_CACHE_SIZE + 1
    litellm.utils.get_catalog_model_info.cache_clear()

    def list_models() -> tuple[object, ...]:
        return tuple(litellm.utils.get_catalog_model_info(model, "openai") for model in models)

    first_listing: Final = list_models()
    built_by_first_listing: Final = litellm.utils.get_catalog_model_info.cache_info().misses

    assert list_models() == first_listing
    assert litellm.utils.get_catalog_model_info.cache_info().misses == built_by_first_listing


def _other_models_wider_than_the_default_lru_cache(skipped: str) -> tuple[str, ...]:
    from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE

    return tuple(
        name
        for name, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "openai" and entry.get("mode") == "chat" and name != skipped
    )[: DEFAULT_MAX_LRU_CACHE_SIZE + 1]


def test_a_price_edited_in_place_is_charged_after_a_listing_wider_than_the_default_lru_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    others: Final = _other_models_wider_than_the_default_lru_cache("gpt-4o")
    litellm.get_model_info("gpt-4o")
    try:
        monkeypatch.setitem(litellm.model_cost["gpt-4o"], "input_cost_per_token", 0.5)
        for other in others:
            litellm.get_model_info(other)

        prompt_cost, _ = litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0)

        assert litellm.get_model_info("gpt-4o")["input_cost_per_token"] == 0.5
        assert litellm.utils.get_catalog_model_info("gpt-4o")["input_cost_per_token"] == 0.5
        assert prompt_cost == pytest.approx(500.0)
    finally:
        monkeypatch.undo()
        changed_in_place()


class _HuggingFaceConfigs:
    """Stands in for huggingface.co, answering every model's ``config.json`` with ``max_position_embeddings``."""

    def __init__(self, max_position_embeddings: int) -> None:
        self.max_position_embeddings = max_position_embeddings
        self.down = False

    def get(self, url: str, **_: object) -> object:
        import httpx

        request: Final = httpx.Request("GET", url)
        if self.down:
            raise httpx.ConnectError("huggingface.co is down", request=request)
        return httpx.Response(200, json={"max_position_embeddings": self.max_position_embeddings}, request=request)


_HUGGINGFACE_MODELS: Final = tuple(f"huggingface/example-org/model-{number}" for number in range(65))


class _Clock:
    """Stands in for ``time`` in ``model_cost_table``, with a monotonic clock the test moves by hand."""

    time: Final = staticmethod(time.time)

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    hand_moved: Final = _Clock()
    monkeypatch.setattr("litellm.litellm_core_utils.model_cost_table.time", hand_moved)
    return hand_moved


def _wait_for_model_info_refreshes() -> None:
    for thread in threading.enumerate():
        if thread.name == "litellm-late-model-info":
            thread.join()


def _huggingface_max_tokens() -> set[int | None]:
    return {litellm.get_model_info(model)["max_tokens"] for model in _HUGGINGFACE_MODELS}


@pytest.mark.parametrize("models", [_HUGGINGFACE_MODELS, _HUGGINGFACE_MODELS[:3]], ids=["65 models", "3 models"])
def test_a_changed_upstream_value_is_read_again_once_the_refresh_interval_passes(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, models: tuple[str, ...]
) -> None:
    from litellm.constants import SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS

    upstream: Final = _HuggingFaceConfigs(max_position_embeddings=4096)
    monkeypatch.setattr(litellm.module_level_client, "get", upstream.get)
    litellm.get_model_info.cache_clear()
    assert {litellm.get_model_info(model)["max_tokens"] for model in models} == {4096}

    upstream.max_position_embeddings = 8192
    clock.now += SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS
    for model in models:
        litellm.get_model_info(model)
    _wait_for_model_info_refreshes()

    assert {litellm.get_model_info(model)["max_tokens"] for model in models} == {8192}
    litellm.get_model_info.cache_clear()


def test_server_described_models_wider_than_the_default_lru_cache_recover_once_an_upstream_outage_ends(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    from litellm.constants import SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS

    upstream: Final = _HuggingFaceConfigs(max_position_embeddings=4096)
    upstream.down = True
    monkeypatch.setattr(litellm.module_level_client, "get", upstream.get)
    litellm.get_model_info.cache_clear()
    assert _huggingface_max_tokens() == {None}

    upstream.down = False
    clock.now += SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS
    _huggingface_max_tokens()
    _wait_for_model_info_refreshes()

    assert _huggingface_max_tokens() == {4096}
    litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("server_is_down", [False, True], ids=["server answers", "server is down"])
def test_a_listing_after_the_refresh_interval_answers_from_what_it_has_while_the_server_has_not_answered(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, server_is_down: bool
) -> None:
    from litellm.constants import SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS

    upstream: Final = _HuggingFaceConfigs(max_position_embeddings=4096)
    lister: Final = threading.current_thread()
    server_answers: Final = threading.Event()
    answered_refreshes: Final[list[str]] = []

    def get(url: str, **kwargs: object) -> object:
        if threading.current_thread() is lister:
            return upstream.get(url, **kwargs)
        _ = server_answers.wait(timeout=30)
        answered_refreshes.append(url)
        return upstream.get(url, **kwargs)

    monkeypatch.setattr(litellm.module_level_client, "get", get)
    litellm.get_model_info.cache_clear()
    try:
        assert _huggingface_max_tokens() == {4096}
        upstream.max_position_embeddings = 8192
        upstream.down = server_is_down
        clock.now += SERVER_DERIVED_MODEL_INFO_REFRESH_SECONDS

        while_the_server_is_silent: Final = (_huggingface_max_tokens(), list(answered_refreshes))
        server_answers.set()
        _wait_for_model_info_refreshes()

        assert (while_the_server_is_silent, _huggingface_max_tokens(), len(answered_refreshes) > 0) == (
            ({4096}, []),
            {None if server_is_down else 8192},
            True,
        )
    finally:
        server_answers.set()
        _wait_for_model_info_refreshes()
        litellm.get_model_info.cache_clear()


def test_refreshing_one_model_in_a_full_cache_sends_no_caller_back_to_the_server_for_another(clock: _Clock) -> None:
    from litellm.litellm_core_utils.model_cost_table import VersionCached

    lister: Final = threading.current_thread()
    asked_by_the_lister: Final[list[str]] = []
    models: Final = [f"model-{number}" for number in range(8)]

    def look_up(model: str) -> str:
        if threading.current_thread() is lister:
            asked_by_the_lister.append(model)
        return model

    cached: Final = VersionCached(look_up, maxsize=len(models), refreshed_every=60)
    assert cached(models[0]) == models[0]
    clock.now += 30
    assert [cached(model) for model in models[1:]] == models[1:]
    clock.now += 30
    assert cached(models[0]) == models[0]
    _wait_for_model_info_refreshes()

    assert ([cached(model) for model in models], asked_by_the_lister) == (models, models)


def test_a_refreshed_model_in_a_full_cache_keeps_its_refreshed_answer_when_another_model_is_added(
    clock: _Clock,
) -> None:
    from litellm.litellm_core_utils.model_cost_table import VersionCached

    served: Final = {"size": 4096}
    cached: Final = VersionCached(lambda model: (model, served["size"]), maxsize=4, refreshed_every=60)
    models: Final = [f"model-{number}" for number in range(4)]
    assert [cached(model) for model in models] == [(model, 4096) for model in models]
    served["size"] = 8192
    clock.now += 60
    assert cached(models[0]) == (models[0], 4096)
    _wait_for_model_info_refreshes()
    assert cached(models[0]) == (models[0], 8192)

    assert cached("one-more-model") == ("one-more-model", 8192)

    assert cached(models[0]) == (models[0], 8192)


def test_a_second_listing_of_more_server_described_models_than_the_default_lru_cache_asks_the_server_nothing(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    upstream: Final = _HuggingFaceConfigs(max_position_embeddings=4096)
    asked: Final[list[str]] = []

    def get(url: str, **kwargs: object) -> object:
        asked.append(url)
        return upstream.get(url, **kwargs)

    monkeypatch.setattr(litellm.module_level_client, "get", get)
    litellm.get_model_info.cache_clear()
    assert _huggingface_max_tokens() == {4096}
    first_listing: Final = len(asked)

    assert _huggingface_max_tokens() == {4096}

    assert (first_listing, len(asked)) == (len(_HUGGINGFACE_MODELS), len(_HUGGINGFACE_MODELS))
    litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("model", ["ollama/price-edited-model", "huggingface/example-org/price-edited-model"])
def test_a_price_edited_in_place_on_a_server_described_model_is_charged_on_the_next_call(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, model: str
) -> None:
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    monkeypatch.setattr(litellm.module_level_client, "get", _HuggingFaceConfigs(max_position_embeddings=4096).get)
    provider: Final = model.partition("/")[0]
    row: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "litellm_provider": provider}
    litellm.register_model({model: {**row, "mode": "chat", "max_tokens": 4096}})
    try:
        assert litellm.get_model_info(model)["input_cost_per_token"] == 0.001
        litellm.model_cost[model]["input_cost_per_token"] = 0.5

        prompt_cost, _ = litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=0)

        assert litellm.get_model_info(model)["input_cost_per_token"] == 0.5
        assert prompt_cost == pytest.approx(500.0)
    finally:
        litellm.model_cost.pop(model, None)
        changed_in_place()


def test_a_price_edited_in_place_on_an_ollama_model_is_the_rate_a_call_records() -> None:
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    model: Final = "ollama/rate-edited-model"
    row: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "litellm_provider": "ollama"}
    litellm.register_model({model: {**row, "mode": "chat", "max_tokens": 4096}})
    try:
        assert litellm.utils.get_model_info_for_call(model, "ollama", None, None)["input_cost_per_token"] == 0.001
        litellm.model_cost[model]["input_cost_per_token"] = 0.5

        assert litellm.utils.get_model_info_for_call(model, "ollama", None, None)["input_cost_per_token"] == 0.5
    finally:
        litellm.model_cost.pop(model, None)
        changed_in_place()


def test_a_failed_lookup_is_not_retried_early_when_the_refresh_interval_turns_over(clock: _Clock) -> None:
    from litellm.litellm_core_utils.model_cost_table import FailedLookup, VersionCached

    asked: Final[list[str]] = []

    def look_up(model: str) -> FailedLookup[str]:
        asked.append(model)
        return FailedLookup("unknown")

    cached: Final = VersionCached(look_up, refreshed_every=60)
    clock.now = 1019.0
    assert cached("some-model") == "unknown"

    clock.now = 1021.0

    assert (cached("some-model"), asked) == ("unknown", ["some-model"])


def test_a_caller_deleting_key_from_the_model_info_it_was_handed_still_gets_model_info_and_costs() -> None:
    litellm.get_model_info.cache_clear()
    handed: Final = litellm.get_model_info("gpt-4o")
    expected_cost: Final = litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0)
    try:
        del handed["key"]

        assert litellm.get_model_info("gpt-4o")["max_input_tokens"] == handed["max_input_tokens"]
        assert litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0) == expected_cost
    finally:
        litellm.get_model_info.cache_clear()


class _RaisesWhenPickled:
    def __reduce__(self) -> str:
        raise ValueError("this value cannot be pickled")


def test_a_row_holding_a_value_that_raises_when_pickled_is_still_priced(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    litellm.get_model_info("gpt-4o")
    expected_cost: Final = litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0)
    try:
        monkeypatch.setitem(litellm.model_cost["gpt-4o"], "custom_note", _RaisesWhenPickled())

        assert litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0) == expected_cost
        assert litellm.get_model_info("gpt-4o")["input_cost_per_token"] == expected_cost[0] / 1000
    finally:
        monkeypatch.undo()
        changed_in_place()


@pytest.mark.parametrize(
    ("environment", "expected_size"),
    [
        ({}, 8192),
        ({"DEFAULT_MAX_LRU_CACHE_SIZE": "   "}, 8192),
        ({"DEFAULT_MAX_LRU_CACHE_SIZE": "not-a-number"}, 8192),
        ({"DEFAULT_MAX_LRU_CACHE_SIZE": "0"}, 0),
        ({"DEFAULT_MAX_LRU_CACHE_SIZE": "128"}, 128),
        ({"DEFAULT_MAX_LRU_CACHE_SIZE": "128", "MODEL_INFO_CACHE_SIZE": "512"}, 512),
    ],
)
def test_default_max_lru_cache_size_still_sizes_the_model_info_caches_when_an_operator_sets_it(
    monkeypatch: pytest.MonkeyPatch, environment: Mapping[str, str], expected_size: int
) -> None:
    import importlib.util

    import litellm.constants

    monkeypatch.delenv("DEFAULT_MAX_LRU_CACHE_SIZE", raising=False)
    monkeypatch.delenv("MODEL_INFO_CACHE_SIZE", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    spec: Final = importlib.util.spec_from_file_location("constants_under_test", litellm.constants.__file__)
    assert spec is not None and spec.loader is not None
    constants: Final = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(constants)

    assert constants.MODEL_INFO_CACHE_SIZE == expected_size


def test_a_price_edited_in_place_is_charged_on_the_next_call_while_the_model_is_still_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.model_cost_table import changed_in_place

    litellm.get_model_info("gpt-4o")
    litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0)
    try:
        monkeypatch.setitem(litellm.model_cost["gpt-4o"], "input_cost_per_token", 0.5)

        prompt_cost, _ = litellm.cost_per_token(model="gpt-4o", prompt_tokens=1000, completion_tokens=0)

        assert litellm.get_model_info("gpt-4o")["input_cost_per_token"] == 0.5
        assert prompt_cost == pytest.approx(500.0)
    finally:
        monkeypatch.undo()
        changed_in_place()


@pytest.mark.usefixtures("own_model_cost")
def test_local_cost_map_startup_honors_replaced_backup_file(monkeypatch: pytest.MonkeyPatch) -> None:
    replacement: Final = _document_with(
        **{"gpt-4o-mini": {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-05}}
    )
    saved_state: Final = model_cost_inputs.snapshot()
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(GetModelCostMap, "read_local_model_cost_map_bytes", staticmethod(lambda: replacement))
    try:
        rows: Final = load_model_cost_map_for_import("http://127.0.0.1:9/unused.json")
        adopt_model_cost_map(rows)
        rates: Final = model_cost_inputs.rates("gpt-4o-mini")
        info: Final = get_model_cost_map_source_info()

        assert rows["gpt-4o-mini"]["input_cost_per_token"] == 1e-05
        assert litellm.get_model_info("gpt-4o-mini")["input_cost_per_token"] == 1e-05
        assert rates is not None and rates.input_cost_per_token == 1e-05
        assert info["source"] == "local"
        assert info["is_env_forced"] is True
        assert info["source_revision"] == git_blob_id(replacement)
    finally:
        model_cost_inputs.restore(saved_state)


@pytest.mark.usefixtures("own_model_cost")
def test_local_cost_map_reload_honors_replaced_backup_and_keeps_last_on_invalid(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    replacement: Final = _document_with(
        **{"gpt-4o-mini": {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 2e-05}}
    )
    saved_state: Final = model_cost_inputs.snapshot()
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    try:
        monkeypatch.setattr(GetModelCostMap, "read_local_model_cost_map_bytes", staticmethod(lambda: replacement))
        reloaded: Final = asyncio.run(refetch_model_cost_map(url="http://127.0.0.1:9/unused.json"))

        assert isinstance(reloaded, ModelCostMapReloaded)
        assert reloaded.source == "local"
        assert litellm.model_cost["gpt-4o-mini"]["input_cost_per_token"] == 2e-05
        assert get_model_cost_map_provenance()["source_revision"] == git_blob_id(replacement)

        monkeypatch.setattr(GetModelCostMap, "read_local_model_cost_map_bytes", staticmethod(lambda: b"{invalid"))
        with caplog.at_level(logging.WARNING, logger=litellm.verbose_logger.name):
            failed: Final = asyncio.run(refetch_model_cost_map(url="http://127.0.0.1:9/unused.json"))

        assert isinstance(failed, ModelCostMapReloadUnavailable)
        assert litellm.model_cost["gpt-4o-mini"]["input_cost_per_token"] == 2e-05
        assert get_model_cost_map_provenance()["source_revision"] == git_blob_id(replacement)
    finally:
        model_cost_inputs.restore(saved_state)


@pytest.mark.usefixtures("own_model_cost")
@pytest.mark.parametrize(
    "bad_reader",
    [
        staticmethod(lambda: b"{not valid json"),
        staticmethod(lambda: (_ for _ in ()).throw(OSError("missing backup file"))),
    ],
    ids=["invalid-json", "os-error"],
)
def test_local_cost_map_startup_falls_back_to_bundled_when_backup_file_unusable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, bad_reader: object
) -> None:
    saved_state: Final = model_cost_inputs.snapshot()
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(GetModelCostMap, "read_local_model_cost_map_bytes", bad_reader)
    try:
        with caplog.at_level(logging.WARNING, logger=litellm.verbose_logger.name):
            rows: Final = get_model_cost_map("http://127.0.0.1:9/unused.json")

        assert "gpt-4o-mini" in rows
        assert "Using compiled-in bundled map" in caplog.text
    finally:
        model_cost_inputs.restore(saved_state)
