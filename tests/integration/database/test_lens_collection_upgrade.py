from typing import Final

import pytest
from integration._support.prisma_clients import connected_prisma

from litellm.integrations.lens.collection import (
    CollectionSettings,
    LensSubject,
    Writer,
    activate_collection,
    collection_decisions,
    find_entities,
    preserve_legacy_batch,
    read_collection_settings,
    update_collection,
    write_rule,
)


@pytest.mark.asyncio
async def test_activation_preserves_existing_exclusions_once_and_admins_can_clear_them() -> None:
    async with connected_prisma() as prisma, prisma.tx() as db:
        await db.execute_raw('CREATE TEMP TABLE "LiteLLM_Config" (param_name text PRIMARY KEY, param_value jsonb)')
        await db.execute_raw(
            'CREATE TEMP TABLE "LiteLLM_VerificationToken" (token text PRIMARY KEY, key_alias text, key_name text, '
            "user_id text, team_id text, organization_id text, metadata jsonb)"
        )
        await db.execute_raw(
            'CREATE TEMP TABLE "LiteLLM_TeamTable" (team_id text PRIMARY KEY, team_alias text, organization_id text, metadata jsonb)'
        )
        await db.execute_raw(
            """INSERT INTO "LiteLLM_VerificationToken" (token,key_alias,metadata)
               VALUES ('first','first','{"lens_enabled":false}'),('second','second','{"lens_enabled":true}')"""
        )
        await db.execute_raw(
            """INSERT INTO "LiteLLM_TeamTable" (team_id,team_alias,metadata)
               VALUES ('team','team','{"lens_enabled":false}')"""
        )

        async def excluded(*, preview: bool = False) -> set[str]:
            keys: Final = await find_entities(
                db, "", rules_only=True, offset=0, limit=10, kind="key", include_legacy_exclusions=preview
            )
            teams: Final = await find_entities(
                db, "", rules_only=True, offset=0, limit=10, kind="team", include_legacy_exclusions=preview
            )
            return {row.id for row in (*keys, *teams) if row.setting is False}

        assert await excluded(preview=True) == {"first", "team"}
        assert await preserve_legacy_batch(db, limit=1)
        assert not await preserve_legacy_batch(db, limit=1)
        await activate_collection(db, "everyone")
        assert await excluded() == {"first", "team"}
        assert await write_rule(db, "key", "first", None)
        assert not await preserve_legacy_batch(db, limit=1)
        await activate_collection(db, "selected")
        assert await excluded() == {"team"}


_COLLECTION_TABLES: Final = (
    'CREATE TEMP TABLE "LiteLLM_Config" (param_name text PRIMARY KEY, param_value jsonb)',
    'CREATE TEMP TABLE "LiteLLM_VerificationToken" (token text PRIMARY KEY, key_alias text, key_name text, '
    "user_id text, team_id text, organization_id text, metadata jsonb)",
    'CREATE TEMP TABLE "LiteLLM_UserTable" (user_id text PRIMARY KEY, user_email text, user_alias text, '
    "organization_id text, lens_collection_rule boolean, lens_admin_excluded boolean DEFAULT false, "
    "lens_self_opted_out boolean DEFAULT false)",
    'CREATE TEMP TABLE "LiteLLM_TeamTable" (team_id text PRIMARY KEY, team_alias text, organization_id text, '
    "metadata jsonb)",
    'CREATE TEMP TABLE "LiteLLM_OrganizationTable" (organization_id text PRIMARY KEY, organization_alias text, '
    "lens_collection_rule boolean)",
    """INSERT INTO "LiteLLM_OrganizationTable" (organization_id) VALUES ('org')""",
    """INSERT INTO "LiteLLM_TeamTable" (team_id, organization_id, metadata) VALUES
       ('team', 'org', '{}'), ('legacy-off-team', NULL, '{"lens_enabled": false}'), ('billed-team', NULL, '{}')""",
    """INSERT INTO "LiteLLM_UserTable" (user_id) VALUES ('owner'), ('opted-out'), ('excluded')""",
    """UPDATE "LiteLLM_UserTable" SET lens_self_opted_out = (user_id = 'opted-out'),
       lens_admin_excluded = (user_id = 'excluded')""",
    """INSERT INTO "LiteLLM_VerificationToken" (token, user_id, team_id, metadata) VALUES
       ('key', 'owner', 'team', '{}'),
       ('legacy-off-key', 'owner', 'team', '{"lens_enabled": false}'),
       ('legacy-on-key', 'owner', 'legacy-off-team', '{"lens_enabled": true}'),
       ('legacy-team-key', 'owner', 'legacy-off-team', '{}'),
       ('opted-out-key', 'opted-out', 'team', '{}'),
       ('excluded-key', 'excluded', 'team', '{}')""",
)


async def _effective(db: Writer, key: str, **subject: str | bool | None) -> tuple[bool, str]:
    asked: Final = LensSubject(key_id=key, **subject)
    decision: Final = (await collection_decisions(db, (asked,)))[asked]
    return decision.enabled, decision.source


@pytest.mark.asyncio
async def test_stored_rules_decide_collection_the_same_way_before_and_after_an_administrator_configures_it() -> None:
    async with connected_prisma() as prisma, prisma.tx() as db:
        for statement in _COLLECTION_TABLES:
            await db.execute_raw(statement)

        assert await read_collection_settings(db) == CollectionSettings()
        assert await _effective(db, "key") == (True, "gateway")
        assert await _effective(db, "legacy-off-key") == (False, "key")
        assert await _effective(db, "legacy-team-key") == (False, "team")
        assert await _effective(db, "legacy-on-key") == (True, "key")
        assert await _effective(db, "opted-out-key") == (False, "optedOut")
        assert await _effective(db, "excluded-key") == (False, "excluded")
        assert await _effective(db, "signed-token", key_setting=False) == (False, "key")
        unconfigured: Final = LensSubject(key_id="key")
        assert (await collection_decisions(db, (unconfigured,), automatic=True))[unconfigured].source == "unconfigured"

        assert (await update_collection(db, CollectionSettings(mode="selected"))).mode == "selected"
        assert await _effective(db, "key") == (False, "gateway")
        assert await write_rule(db, "organization", "org", True)
        assert await _effective(db, "key") == (True, "organization")
        assert await write_rule(db, "team", "team", False)
        assert await _effective(db, "key") == (False, "team")
        assert await write_rule(db, "user", "owner", True)
        assert await _effective(db, "key") == (True, "user")
        assert await write_rule(db, "key", "key", False)
        assert await _effective(db, "key") == (False, "key")
        assert await _effective(db, "key", billing_team_id="billed-team") == (False, "key")
        assert await write_rule(db, "key", "key", None)
        assert await _effective(db, "key", billing_team_id="billed-team") == (True, "user")
        assert await write_rule(db, "user", "owner", None)
        assert await _effective(db, "key", billing_team_id="billed-team") == (False, "gateway")
        assert await _effective(db, "excluded-key") == (False, "excluded")
        assert not await write_rule(db, "team", "missing-team", True)
        assert await _effective(db, "rotated-away", key_rule=False, user_id="owner") == (False, "key")
        assert await _effective(db, "rotated-away", key_rule=True) == (True, "key")
        assert await _effective(db, "rotated-away", team_id="deleted-team", team_rule=True) == (True, "team")
        assert await _effective(db, "key", key_rule=True, team_rule=True) == (False, "team")
        assert await _effective(db, "legacy-on-key") == (False, "gateway")
        assert await _effective(db, "legacy-on-key", team_id="team") == (False, "team")
        assert await _effective(db, "key", user_id="excluded") == (False, "excluded")

        saved: Final = await update_collection(db, CollectionSettings(mode="everyone", message_content=True))
        assert saved == await read_collection_settings(db) == CollectionSettings(mode="everyone", message_content=True)
        everyone: Final = LensSubject(key_id="legacy-on-key")
        allowed: Final = (await collection_decisions(db, (everyone,), automatic=True))[everyone]
        assert (allowed.enabled, allowed.source, allowed.message_content, allowed.configured) == (
            True,
            "gateway",
            True,
            True,
        )
        assert (await update_collection(db, CollectionSettings(mode="paused"))).message_content is True
        assert await _effective(db, "legacy-on-key") == (False, "paused")


@pytest.mark.asyncio
async def test_one_query_decides_a_whole_batch_and_keeps_each_answer_with_its_subject() -> None:
    async with connected_prisma() as prisma, prisma.tx() as db:
        for statement in _COLLECTION_TABLES:
            await db.execute_raw(statement)
        await update_collection(db, CollectionSettings(mode="everyone"))
        subjects: Final = tuple(
            LensSubject(key_id=key) for key in ("excluded-key", "key", "opted-out-key", "legacy-team-key", "unknown")
        )
        decisions: Final = await collection_decisions(db, subjects)
        assert [(decisions[subject].enabled, decisions[subject].source) for subject in subjects] == [
            (False, "excluded"),
            (True, "gateway"),
            (False, "optedOut"),
            (True, "gateway"),
            (True, "gateway"),
        ]
