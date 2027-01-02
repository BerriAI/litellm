import asyncio
import base64
import binascii
import json
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final

import google.auth
import httpx2 as httpx
import pytest
import respx
from google.auth.credentials import Credentials
from pydantic import ValidationError

import litellm
import litellm.proxy.proxy_server
from litellm.secret_managers.google_secret_manager import GoogleSecretManager
from litellm.secret_managers.main import get_secret
from litellm.types.secret_managers.main import KeyManagementSettings


@dataclass(frozen=True, slots=True)
class _CachedVertexCredentials:
    token: str
    quota_project_id: str | None
    expired: bool = False

    def refresh(self, request: object) -> None:
        return None


def _google_secret_manager(
    monkeypatch: pytest.MonkeyPatch,
    project_id: str,
) -> GoogleSecretManager:
    monkeypatch.setenv("GOOGLE_SECRET_MANAGER_PROJECT_ID", project_id)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    secret_manager: Final = GoogleSecretManager()
    credentials: Final = _CachedVertexCredentials(
        token="test-gsm-token",
        quota_project_id=project_id,
    )
    vertex_chat_completion: Final = litellm.vertex_chat_completion
    monkeypatch.setitem(
        vertex_chat_completion._credentials_project_mapping,
        (None, project_id),
        (credentials, project_id),
    )
    return secret_manager


def test_google_secret_manager_decodes_secret_and_requests_latest_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "test-secret-project"
    secret_manager: Final = _google_secret_manager(monkeypatch, project_id)
    secret_url: Final = (
        f"https://secretmanager.googleapis.com/v1/projects/{project_id}/secrets/OPENAI_API_KEY/versions/latest:access"
    )
    encoded_secret: Final = base64.b64encode(b"anything").decode("ascii")
    upstream: Final[respx.MockRouter]

    with respx.mock(assert_all_called=True) as upstream:
        secret_route: Final = upstream.get(secret_url).respond(
            200,
            json={"payload": {"data": encoded_secret}},
        )

        result: Final = secret_manager.get_secret_from_google_secret_manager("OPENAI_API_KEY")

        assert result == "anything"
        assert secret_route.called
        assert len(upstream.calls) == 1
        assert str(upstream.calls.last.request.url) == secret_url
        assert upstream.calls.last.request.headers["Authorization"] == "Bearer test-gsm-token"


def test_google_secret_manager_returns_cached_values_without_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "test-secret-project"
    secret_manager: Final = _google_secret_manager(monkeypatch, project_id)
    secret_manager.cache.set_cache("cached-none", None)
    secret_manager.cache.set_cache("cached-string", "lite-llm")
    upstream: Final[respx.MockRouter]

    with respx.mock() as upstream:
        missing_value: Final = secret_manager.get_secret_from_google_secret_manager("cached-none")
        cached_value: Final = secret_manager.get_secret_from_google_secret_manager("cached-string")

        assert missing_value is None
        assert cached_value == "lite-llm"
        assert upstream.calls.call_count == 0


PROJECT_ID: Final = "unit-test-project"
SECRETS_URL: Final = f"https://secretmanager.googleapis.com/v1/projects/{PROJECT_ID}/secrets"
SECRET_NAME: Final = "UNIT_TEST_GOOGLE_SECRET"
ACCESS_URL: Final = (
    f"https://secretmanager.googleapis.com/v1/projects/{PROJECT_ID}/secrets/{SECRET_NAME}/versions/latest:access"
)
SECRET_VALUE: Final = "s3cr3t-value"
ENCODED_SECRET: Final = base64.b64encode(SECRET_VALUE.encode()).decode("ascii")


class _StaticCredentials(Credentials):
    def refresh(self, request: object) -> None:
        self.token = "unit-test-token"


def _default_credentials(scopes: object = None) -> tuple[Credentials, str]:
    return _StaticCredentials(), PROJECT_ID


def _access_response(body: object) -> httpx.Response:
    return httpx.Response(200, content=json.dumps(body).encode())


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> GoogleSecretManager:
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", None)
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings())
    monkeypatch.setattr(litellm.vertex_chat_completion, "_credentials_project_mapping", OrderedDict())
    monkeypatch.setattr(google.auth, "default", _default_credentials)
    monkeypatch.setenv("GOOGLE_SECRET_MANAGER_PROJECT_ID", PROJECT_ID)
    monkeypatch.delenv("GOOGLE_SECRET_MANAGER_ALWAYS_READ_SECRET_MANAGER", raising=False)
    monkeypatch.delenv("GOOGLE_SECRET_MANAGER_REFRESH_INTERVAL", raising=False)
    monkeypatch.delenv("GCS_PATH_SERVICE_ACCOUNT", raising=False)
    monkeypatch.delenv("GCS_MOCK", raising=False)
    monkeypatch.delenv(SECRET_NAME, raising=False)
    return GoogleSecretManager()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "secret_id", "create_status"),
    [
        ("my/path A.☃_1", "my-path-A--_1-5883320083357dbf", 200),
        ("my/path A.☃_1", "my-path-A--_1-5883320083357dbf", 409),
        ("my/path A.☃_1", "my-path-A--_1-5883320083357dbf", 403),
        ("A" * 255, "A" * 238 + "-ae53ef4fa49739df", 200),
        ("A" * 256, "A" * 238 + "-e075f2f51cad23d0", 200),
    ],
)
@respx.mock
async def test_async_write_appends_only_after_creation_or_conflict(
    manager: GoogleSecretManager, name: str, secret_id: str, create_status: int
) -> None:
    value: Final = "clé ☃"
    create: Final = respx.post(f"{SECRETS_URL}?secretId={secret_id}").respond(create_status, json={})

    if create_status == 403:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await manager.async_write_secret(name, value)
        assert error.value.response.status_code == 403
        assert len(respx.calls) == 1
    else:
        version: Final = {"name": f"projects/{PROJECT_ID}/secrets/{secret_id}/versions/1"}
        add: Final = respx.post(f"{SECRETS_URL}/{secret_id}:addVersion").respond(200, json=version)

        assert await manager.async_write_secret(name, value) == version
        assert json.loads(add.calls.last.request.content) == {
            "payload": {"data": base64.b64encode(value.encode()).decode()}
        }
        assert [call.request for call in respx.calls] == [create.calls.last.request, add.calls.last.request]

    assert json.loads(create.calls.last.request.content) == {"replication": {"automatic": {}}}
    assert create.calls.last.request.headers["Authorization"].split() == ["Bearer", "unit-test-token"]


@pytest.mark.asyncio
@respx.mock
async def test_async_write_keeps_a_generated_id_distinct_from_the_same_logical_name(
    manager: GoogleSecretManager,
) -> None:
    first_id: Final = "app-prod-2621eb028922114c"
    second_id: Final = "app-prod-2621eb028922114c-acc8ae28315bf77e"
    first_create: Final = respx.post(f"{SECRETS_URL}?secretId={first_id}").respond(200, json={})
    first_version: Final = respx.post(f"{SECRETS_URL}/{first_id}:addVersion").respond(200, json={})
    second_create: Final = respx.post(f"{SECRETS_URL}?secretId={second_id}").respond(200, json={})
    second_version: Final = respx.post(f"{SECRETS_URL}/{second_id}:addVersion").respond(200, json={})

    await manager.async_write_secret("app.prod", "first-value")
    await manager.async_write_secret(first_id, "second-value")

    assert [call.request for call in respx.calls] == [
        first_create.calls.last.request,
        first_version.calls.last.request,
        second_create.calls.last.request,
        second_version.calls.last.request,
    ]


@pytest.mark.asyncio
@respx.mock
async def test_async_lifecycle_refreshes_the_shared_read_cache(manager: GoogleSecretManager) -> None:
    name: Final = "team/key"
    secret_id: Final = "team-key-80f7fc1c6c4204b6"
    url: Final = f"{SECRETS_URL}/{secret_id}"
    read: Final = respx.get(f"{url}/versions/latest:access")
    read.side_effect = (
        httpx.Response(404),
        _access_response({"payload": {"data": ENCODED_SECRET}}),
        _access_response({"payload": {"data": base64.b64encode(b"false").decode()}}),
        httpx.Response(404),
    )
    create: Final = respx.post(f"{SECRETS_URL}?secretId={secret_id}").respond(200, json={})
    append: Final = respx.post(f"{url}:addVersion").respond(200, json={})
    delete: Final = respx.delete(url).respond(200, json={})

    assert await manager.async_read_secret(name) is None
    await manager.async_write_secret(name, SECRET_VALUE)
    assert manager.sync_read_secret(name) == SECRET_VALUE
    await manager.async_rotate_secret(name, name, "false")
    assert await manager.async_read_secret(name) == "false"
    assert await manager.async_read_secret(name) == "false"
    await manager.async_delete_secret(name)
    assert await manager.async_read_secret(name) is None
    assert [call.request for call in respx.calls] == [
        read.calls[0].request,
        create.calls.last.request,
        append.calls[0].request,
        read.calls[1].request,
        append.calls[1].request,
        read.calls[2].request,
        delete.calls.last.request,
        read.calls[3].request,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["write", "rotate", "delete", "missing_delete"])
@respx.mock
async def test_in_flight_read_cannot_repopulate_cache_after_mutation(
    manager: GoogleSecretManager, mutation: str
) -> None:
    name: Final = "team/key"
    secret_id: Final = "team-key-80f7fc1c6c4204b6"
    url: Final = f"{SECRETS_URL}/{secret_id}"
    old_value: Final = mutation != "write"
    new_value: Final = mutation in ("write", "rotate")
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def slow_read(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        if old_value:
            return _access_response({"payload": {"data": base64.b64encode(b"old").decode()}})
        return httpx.Response(404)

    read: Final = respx.get(f"{url}/versions/latest:access").mock(side_effect=slow_read)
    pending: Final = asyncio.create_task(manager.async_read_secret(name))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if new_value:
            respx.post(f"{url}:addVersion").respond(200, json={})
            if mutation == "write":
                respx.post(f"{SECRETS_URL}?secretId={secret_id}").respond(200, json={})
                await manager.async_write_secret(name, SECRET_VALUE)
            else:
                await manager.async_rotate_secret(name, name, SECRET_VALUE)
        else:
            respx.delete(url).respond(404 if mutation == "missing_delete" else 200, json={})
            await manager.async_delete_secret(name)
    finally:
        release.set()
        await pending

    if new_value:
        read.respond(200, json={"payload": {"data": ENCODED_SECRET}})
    else:
        read.respond(404)
    assert await manager.async_read_secret(name) == (SECRET_VALUE if new_value else None)
    assert read.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_first", [True, False])
@respx.mock
async def test_logical_reads_share_missing_cache_without_caching_http_errors(
    manager: GoogleSecretManager, sync_first: bool
) -> None:
    name: Final = "team/key"
    route: Final = respx.get(f"{SECRETS_URL}/team-key-80f7fc1c6c4204b6/versions/latest:access")
    route.side_effect = (httpx.Response(403), httpx.Response(403), httpx.Response(404))

    with pytest.raises(httpx.HTTPStatusError) as sync_error:
        manager.sync_read_secret(name)
    assert sync_error.value.response.status_code == 403
    with pytest.raises(httpx.HTTPStatusError) as async_error:
        await manager.async_read_secret(name)
    assert async_error.value.response.status_code == 403

    if sync_first:
        assert manager.sync_read_secret(name) is None
        assert await manager.async_read_secret(name) is None
    else:
        assert await manager.async_read_secret(name) is None
        assert manager.sync_read_secret(name) is None
    assert route.call_count == 3


@pytest.mark.asyncio
@respx.mock
async def test_async_same_name_rotation_creates_secret_if_missing(manager: GoogleSecretManager) -> None:
    url: Final = f"{SECRETS_URL}/team-key-80f7fc1c6c4204b6"
    version: Final = {"name": f"projects/{PROJECT_ID}/secrets/team-key-80f7fc1c6c4204b6/versions/1"}
    add: Final = respx.post(f"{url}:addVersion")
    add.side_effect = (httpx.Response(404), httpx.Response(200, json=version))
    create: Final = respx.post(f"{SECRETS_URL}?secretId=team-key-80f7fc1c6c4204b6").respond(200, json={})

    assert await manager.async_rotate_secret("team/key", "team/key", SECRET_VALUE) == version
    assert json.loads(add.calls.last.request.content) == {"payload": {"data": ENCODED_SECRET}}
    assert [call.request for call in respx.calls] == [
        add.calls[0].request,
        create.calls.last.request,
        add.calls[1].request,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("version_status", [200, 403])
@respx.mock
async def test_async_rename_deletes_old_secret_only_after_writing_new_version(
    manager: GoogleSecretManager, version_status: int
) -> None:
    create: Final = respx.post(f"{SECRETS_URL}?secretId=app-prod-42d5e9a886eba7f9").respond(200, json={})
    add: Final = respx.post(f"{SECRETS_URL}/app-prod-42d5e9a886eba7f9:addVersion").respond(version_status, json={})

    if version_status == 200:
        delete: Final = respx.delete(f"{SECRETS_URL}/app-prod-2621eb028922114c").respond(200, json={})
        await manager.async_rotate_secret("app.prod", "app-prod", SECRET_VALUE)
        assert [call.request for call in respx.calls] == [
            create.calls.last.request,
            add.calls.last.request,
            delete.calls.last.request,
        ]
    else:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await manager.async_rotate_secret("app.prod", "app-prod", SECRET_VALUE)
        assert error.value.response.status_code == 403
        assert [call.request for call in respx.calls] == [create.calls.last.request, add.calls.last.request]


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_status", [404, 403])
@respx.mock
async def test_async_delete_clears_cache_for_missing_secret_but_propagates_other_errors(
    manager: GoogleSecretManager, delete_status: int
) -> None:
    name: Final = "team/key"
    url: Final = f"{SECRETS_URL}/team-key-80f7fc1c6c4204b6"
    read: Final = respx.get(f"{url}/versions/latest:access")
    read.side_effect = (_access_response({"payload": {"data": ENCODED_SECRET}}), httpx.Response(404))
    respx.delete(url).respond(delete_status, json={"error": {"code": delete_status}})

    assert await manager.async_read_secret(name) == SECRET_VALUE
    if delete_status == 404:
        assert await manager.async_delete_secret(name) == {}
        assert await manager.async_read_secret(name) is None
        assert read.call_count == 2
    else:
        with pytest.raises(httpx.HTTPStatusError) as error:
            await manager.async_delete_secret(name)
        assert error.value.response.status_code == 403
        assert await manager.async_read_secret(name) == SECRET_VALUE
        assert read.call_count == 1


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"payload": {"data": ENCODED_SECRET}}, SECRET_VALUE),
        (
            {
                "name": f"projects/123456/secrets/{SECRET_NAME}/versions/7",
                "payload": {"data": ENCODED_SECRET, "dataCrc32c": "2932599711"},
            },
            SECRET_VALUE,
        ),
        ({"payload": {"data": ENCODED_SECRET, "labels": {"nested": [1, None]}}, "replication": [1, 2]}, SECRET_VALUE),
        ({"payload": {"data": "czNj\ncjN0 LXZhbHVl"}}, SECRET_VALUE),
        ({"payload": {"data": base64.b64encode("clé ☃".encode()).decode("ascii")}}, "clé ☃"),
        ({"payload": {"data": ""}}, ""),
    ],
)
@respx.mock
def test_secret_is_decoded_from_the_access_response(manager: GoogleSecretManager, body: object, expected: str) -> None:
    route: Final = respx.get(ACCESS_URL).mock(return_value=_access_response(body))

    secret: Final = manager.get_secret_from_google_secret_manager(SECRET_NAME)

    assert secret == expected
    assert type(secret) is str
    assert manager.cache.cache_dict[SECRET_NAME] is secret
    assert route.calls.last.request.headers["Authorization"] == "Bearer unit-test-token"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"name": f"projects/123456/secrets/{SECRET_NAME}/versions/7"},
        {"payload": {}},
        {"payload": {"dataCrc32c": "2932599711"}},
        {"payload": {"data": None}},
    ],
)
@respx.mock
def test_response_without_secret_data_reports_not_found_and_caches_the_miss(
    manager: GoogleSecretManager, body: object
) -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response(body))

    with pytest.raises(ValueError, match=rf"^secret {SECRET_NAME} not found in Google Secret Manager$") as raised:
        manager.get_secret_from_google_secret_manager(SECRET_NAME)

    assert type(raised.value) is ValueError
    assert manager.cache.cache_dict[SECRET_NAME] is None
    assert manager.get_secret_from_google_secret_manager(SECRET_NAME) is None


@pytest.mark.parametrize(
    "body",
    [
        [],
        [{"payload": {"data": ENCODED_SECRET}}],
        [["payload", {"data": ENCODED_SECRET}]],
        ENCODED_SECRET,
        7,
        None,
        True,
        {"payload": None},
        {"payload": []},
        {"payload": [["data", ENCODED_SECRET]]},
        {"payload": ENCODED_SECRET},
        {"payload": ""},
        {"payload": 0},
        {"payload": False},
    ],
)
@respx.mock
def test_response_that_is_not_a_json_object_is_rejected_without_caching(
    manager: GoogleSecretManager, body: object
) -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response(body))

    with pytest.raises(ValidationError) as raised:
        manager.get_secret_from_google_secret_manager(SECRET_NAME)

    assert [error["type"] for error in raised.value.errors()] == ["dict_type"]
    assert ENCODED_SECRET not in str(raised.value)
    assert SECRET_NAME not in manager.cache.cache_dict


@pytest.mark.parametrize("data", [5, 0, 1.5, True, False, [], [ENCODED_SECRET], {}, {"value": ENCODED_SECRET}])
@respx.mock
def test_secret_data_that_is_not_text_is_rejected_without_caching(manager: GoogleSecretManager, data: object) -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response({"payload": {"data": data}}))

    with pytest.raises(ValidationError) as raised:
        manager.get_secret_from_google_secret_manager(SECRET_NAME)

    assert [error["type"] for error in raised.value.errors()] == ["string_type"]
    assert ENCODED_SECRET not in str(raised.value)
    assert SECRET_NAME not in manager.cache.cache_dict


@pytest.mark.parametrize(
    "body",
    [
        [{"payload": {"data": ENCODED_SECRET}}] * 403 + [7],
        {"payload": [{"data": ENCODED_SECRET}] * 403 + [None]},
        {"payload": {"data": [ENCODED_SECRET] * 403 + [429]}},
        {"payload": {"data": {str(position): "Request timed out" for position in range(403, 430)}}},
    ],
)
@respx.mock
def test_rejection_of_a_long_response_names_no_position_or_content_from_it(
    manager: GoogleSecretManager, body: object
) -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response(body))

    with pytest.raises(ValidationError) as raised:
        manager.get_secret_from_google_secret_manager(SECRET_NAME)

    message: Final = str(raised.value)
    assert [error["loc"] for error in raised.value.errors()] == [()]
    assert [fragment for fragment in ("403", "429", "Request timed out", ENCODED_SECRET) if fragment in message] == []
    assert SECRET_NAME not in manager.cache.cache_dict


@pytest.mark.parametrize(
    ("data", "error_class"),
    [
        ("abc", binascii.Error),
        (base64.b64encode(b"\xff\xfe").decode("ascii"), UnicodeDecodeError),
        ("éééé", ValueError),
    ],
)
@respx.mock
def test_undecodable_secret_text_keeps_raising_the_decoder_error(
    manager: GoogleSecretManager, data: str, error_class: type[Exception]
) -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response({"payload": {"data": data}}))

    with pytest.raises(error_class) as raised:
        manager.get_secret_from_google_secret_manager(SECRET_NAME)

    assert type(raised.value) is error_class
    assert SECRET_NAME not in manager.cache.cache_dict


@pytest.mark.usefixtures("manager")
@respx.mock
def test_get_secret_reads_through_the_configured_manager() -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response({"payload": {"data": ENCODED_SECRET}}))

    assert get_secret(SECRET_NAME) == SECRET_VALUE


@pytest.mark.usefixtures("manager")
@pytest.mark.parametrize(
    "body",
    [
        [],
        {"payload": None},
        {"payload": ENCODED_SECRET},
        {"payload": {"data": 5}},
        {"payload": {"data": [ENCODED_SECRET]}},
        {"payload": {}},
        [{"payload": {"data": ENCODED_SECRET}}] * 403 + [7],
        {"payload": {"data": [ENCODED_SECRET] * 403 + [429]}},
        {"payload": "Request timed out"},
    ],
)
@respx.mock
def test_get_secret_falls_back_to_the_environment_when_the_response_is_unusable(
    monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    monkeypatch.setenv(SECRET_NAME, "from-environment")
    respx.get(ACCESS_URL).mock(return_value=_access_response(body))

    assert get_secret(SECRET_NAME) == "from-environment"


@pytest.mark.usefixtures("manager")
@pytest.mark.parametrize(
    "body",
    [
        [{"payload": {"data": ENCODED_SECRET}}] * 403 + [7],
        {"payload": None},
        {"payload": {"data": [ENCODED_SECRET] * 403 + [429]}},
        {"payload": {"data": 429}},
        {"payload": {}},
    ],
)
@respx.mock
def test_get_secret_returns_none_when_the_response_is_unusable_and_the_environment_has_no_value(body: object) -> None:
    respx.get(ACCESS_URL).mock(return_value=_access_response(body))

    assert get_secret(SECRET_NAME) is None


@respx.mock
def test_a_read_that_started_before_a_secret_was_forgotten_does_not_cache_the_old_value(
    manager: GoogleSecretManager,
) -> None:
    release, first_request = threading.Event(), threading.Event()

    def answer(request: httpx.Request) -> httpx.Response:
        if first_request.is_set():
            return _access_response({"payload": {"data": base64.b64encode(b"after-rotation").decode("ascii")}})
        first_request.set()
        release.wait(timeout=5)
        return _access_response({"payload": {"data": base64.b64encode(b"before-rotation").decode("ascii")}})

    respx.get(ACCESS_URL).mock(side_effect=answer)
    with ThreadPoolExecutor(max_workers=1) as pool:
        in_flight = pool.submit(manager.get_secret_from_google_secret_manager, SECRET_NAME)
        assert first_request.wait(timeout=5), "the first read never reached Google"
        manager.forget_cached_secret(SECRET_NAME)
        release.set()
        old_read = in_flight.result(timeout=5)

    assert (old_read, manager.get_secret_from_google_secret_manager(SECRET_NAME)) == (
        "before-rotation",
        "after-rotation",
    )


@respx.mock
def test_a_forgotten_secret_is_read_from_google_again(manager: GoogleSecretManager) -> None:
    route: Final = respx.get(ACCESS_URL).mock(
        side_effect=[
            _access_response({"payload": {"data": base64.b64encode(b"before-rotation").decode("ascii")}}),
            _access_response({"payload": {"data": base64.b64encode(b"after-rotation").decode("ascii")}}),
        ]
    )

    first: Final = manager.get_secret_from_google_secret_manager(SECRET_NAME)
    cached: Final = manager.get_secret_from_google_secret_manager(SECRET_NAME)
    manager.forget_cached_secret(SECRET_NAME)
    reread: Final = manager.get_secret_from_google_secret_manager(SECRET_NAME)

    assert (first, cached, reread, route.call_count) == ("before-rotation", "before-rotation", "after-rotation", 2)
