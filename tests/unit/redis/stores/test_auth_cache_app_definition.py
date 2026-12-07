"""The customer app definition the Rust auth store reads and caches, against Python's own model and reader. The stored
values and entry literals are the ones ``litellm/rust/crates/auth-store/tests/app_definition.rs`` reads from Postgres
and ``litellm/rust/crates/redis-store/tests/auth_cache_app_definition.rs`` round-trips through Redis. Change all three
together."""

import json
from typing import Final

import pytest

from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_helpers.apps import AppStore
from litellm.redis.stores.auth_cache import AuthObject
from tests.unit.proxy.management_helpers.test_apps import AppDatabase
from tests.unit.proxy.management_helpers.test_customer_hierarchy import NOW


@pytest.mark.parametrize(
    ("stored", "entry"),
    [
        (None, '{"resource_type": null, "auto_create_customers_without_app": true}'),
        (
            {"resource_type": "team", "auto_create_customers_without_app": False, "locked": True},
            '{"resource_type": "team", "auto_create_customers_without_app": false}',
        ),
        (
            json.dumps({"resource_type": "virtual_key"}),
            '{"resource_type": "virtual_key", "auto_create_customers_without_app": true}',
        ),
    ],
    ids=["no_row", "a_locked_definition", "a_definition_stored_as_json_text"],
)
@pytest.mark.asyncio
async def test_the_proxy_caches_the_stored_definition_in_the_bytes_the_rust_store_caches(
    stored: object, entry: str
) -> None:
    database: Final = AppDatabase()
    if stored is not None:
        await database.litellm_config.create({"param_name": "customer_app_definition", "param_value": stored})
    cache: Final = UserApiKeyCache()

    await AppStore(database, NOW, cache=cache).definition()

    assert json.dumps(cache.get_local(AuthObject.customer_app_definition())) == entry
