from typing import Final
from unittest.mock import AsyncMock

import pytest

from tests.unit.proxy.management_helpers.test_bulk_user_creation import ADMIN, INTERNAL, _FakePrisma, _run

pytestmark = pytest.mark.usefixtures("row_stores")


@pytest.mark.asyncio
async def test_only_proxy_admin_sets_a_config_model_list_on_a_created_key() -> None:
    config: Final = {"model_list": [{"model_name": "gpt-4o"}]}
    generate_key: Final = AsyncMock(return_value={"token": "test-created-token"})

    rows: Final = [
        {"user_id": "u1", "auto_create_key": True, "config": config},
        {"user_id": "u2", "auto_create_key": False, "config": config},
        {"user_id": "u3", "auto_create_key": True},
        {"user_id": "u4", "auto_create_key": True, "config": {"x": 1}},
    ]

    prisma: Final = _FakePrisma()
    response: Final = await _run(prisma, rows, caller=INTERNAL, generate_key=generate_key)

    assert [r.success for r in response.data] == [False, True, True, True]
    assert response.data[0].error == "Only proxy admins can set config.model_list on a key."
    assert [call.kwargs["user_id"] for call in generate_key.await_args_list] == ["u3", "u4"]

    admin_response: Final = await _run(_FakePrisma(), rows[:1], caller=ADMIN, generate_key=generate_key)

    assert [r.success for r in admin_response.data] == [True]
    assert [call.kwargs["user_id"] for call in generate_key.await_args_list] == ["u3", "u4", "u1"]
