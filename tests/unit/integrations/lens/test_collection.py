from collections.abc import Callable
from typing import Final

import pytest

from litellm.integrations.lens.collection import (
    CollectionMode,
    CollectionSettings,
    LensSubject,
    collection_decisions,
    read_collection_settings,
    resolve_collection,
)
from tests.unit.integrations.lens.collection_database import CollectionDatabase


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ((False, True, True, True), (False, "key")),
        ((None, False, True, True), (False, "user")),
        ((None, None, False, True), (False, "team")),
        ((None, None, None, True), (True, "organization")),
        ((None, None, None, None), (False, "gateway")),
    ],
)
def test_selected_collection_uses_the_closest_rule(
    overrides: tuple[bool | None, bool | None, bool | None, bool | None], expected: tuple[bool, str]
) -> None:
    result: Final = resolve_collection("selected", *overrides)
    assert (result.enabled, result.source) == expected


@pytest.mark.parametrize(("excluded", "opted_out"), [(True, False), (False, True), (True, True)])
def test_individual_privacy_wins_over_explicit_enrollment(excluded: bool, opted_out: bool) -> None:
    assert not resolve_collection("everyone", True, True, True, True, excluded, opted_out).enabled
    assert not resolve_collection("paused", True, True, True, True).enabled


@pytest.mark.asyncio
async def test_gateway_traces_wait_for_an_administrator_while_existing_exports_keep_their_default(
    collection_database: Callable[..., CollectionDatabase],
) -> None:
    database: Final = collection_database(None)
    subject: Final = LensSubject(key_id="key", user_id="owner")
    gateway: Final = (await collection_decisions(database, (subject,), automatic=True))[subject]
    existing: Final = (await collection_decisions(database, (subject,)))[subject]
    assert (gateway.enabled, gateway.source) == (False, "unconfigured")
    assert (existing.enabled, existing.configured) == (True, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("selected", "everyone", "paused"))
async def test_the_mode_an_administrator_saved_is_read_back(
    mode: CollectionMode, collection_database: Callable[..., CollectionDatabase]
) -> None:
    assert await read_collection_settings(collection_database(mode)) == CollectionSettings(mode=mode)


@pytest.mark.asyncio
async def test_a_gateway_with_no_saved_settings_is_unconfigured() -> None:
    class NoRows:
        async def query_raw(self, query: str, *args: object) -> object:
            return []

    assert (await read_collection_settings(NoRows())).mode is None
