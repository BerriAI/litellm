from typing import Final

import pytest
from integration._support.prisma_clients import connected_prisma

from litellm.integrations.lens.collection import activate_collection, find_entities, preserve_legacy_batch, write_rule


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
