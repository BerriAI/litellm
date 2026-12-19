from datetime import datetime, timezone
from typing import Final

from litellm.repositories.personal_access_token_repository import PersonalAccessTokenRepository, PersonalAccessTokenRow
from tests.unit.repositories.personal_access_token_table import FIRST_CREATED_AT, TokenDatabase

GRANTS: Final = [{"action": "models.read", "target": {"user_id": "owner"}}]
EXPIRES_AT: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
OWNER_CREATED_AT: Final = datetime(2025, 6, 1, tzinfo=timezone.utc)


async def _stored(repository: PersonalAccessTokenRepository, token_hash: str, user_id: str) -> PersonalAccessTokenRow:
    return await repository.create(
        token_id=f"id-of-{token_hash}",
        token_hash=token_hash,
        name=f"name of {token_hash}",
        user_id=user_id,
        owner_created_at=OWNER_CREATED_AT,
        grants=GRANTS,
        expires_at=EXPIRES_AT,
    )


async def test_a_created_token_reads_back_by_hash_and_by_id_as_the_row_that_was_stored() -> None:
    repository: Final = PersonalAccessTokenRepository(TokenDatabase(), use_writer=True)
    created: Final = await _stored(repository, "hash-a", "owner")
    assert created == PersonalAccessTokenRow(
        token_id="id-of-hash-a",
        token_hash="hash-a",
        name="name of hash-a",
        user_id="owner",
        owner_created_at=OWNER_CREATED_AT,
        grants=GRANTS,
        expires_at=EXPIRES_AT,
        created_at=FIRST_CREATED_AT,
    )
    assert await repository.find_by_hash("hash-a") == created
    assert await repository.find_by_id(created.token_id) == created
    assert await repository.find_by_hash("hash-b") is None
    assert await repository.find_by_id("no-such-token") is None


async def test_a_users_tokens_list_newest_first_without_another_users() -> None:
    repository: Final = PersonalAccessTokenRepository(TokenDatabase(), use_writer=True)
    older: Final = await _stored(repository, "hash-a", "owner")
    await _stored(repository, "hash-b", "stranger")
    newer: Final = await _stored(repository, "hash-c", "owner")
    assert await repository.list_for_user("owner") == (newer, older)
    assert await repository.list_for_user("nobody") == ()


async def test_a_deleted_token_is_gone_and_its_neighbours_stay() -> None:
    repository: Final = PersonalAccessTokenRepository(TokenDatabase(), use_writer=True)
    deleted: Final = await _stored(repository, "hash-a", "owner")
    kept: Final = await _stored(repository, "hash-b", "owner")
    await repository.delete(deleted.token_id)
    await repository.delete(deleted.token_id)
    assert await repository.find_by_hash("hash-a") is None
    assert await repository.list_for_user("owner") == (kept,)


async def test_tokens_are_found_by_a_set_of_hashes_in_one_read_and_unknown_hashes_find_nothing() -> None:
    database: Final = TokenDatabase()
    repository: Final = PersonalAccessTokenRepository(database, use_writer=True)
    first: Final = await _stored(repository, "hash-a", "owner")
    await _stored(repository, "hash-b", "owner")
    third: Final = await _stored(repository, "hash-c", "stranger")
    found: Final = await repository.find_by_hashes(("hash-a", "hash-c", "hash-nobody-holds"))
    assert sorted(found, key=lambda row: row.token_hash) == [first, third]
    assert database.table.set_reads == 1
    assert await repository.find_by_hashes(()) == ()
    assert database.table.set_reads == 1
