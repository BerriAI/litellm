import asyncio
import base64
import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import pytest

from litellm.llms.vertex_ai.credentials_source import VertexCredentialsJson
from litellm.models.credentials import CredentialItem
from litellm.proxy.agent_discovery import credentials
from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.credentials import Lookup, environment
from litellm.proxy.agent_discovery.records import Unavailable

AWS: Final = DiscoverySource(
    name="prod", credential_name="qa", provider="aws_agentcore", account="123456789012", region="us-east-1"
)
AZURE: Final = DiscoverySource(
    name="prod", credential_name="qa", provider="azure_foundry", account="finance", project="billing"
)
VERTEX: Final = DiscoverySource(
    name="prod",
    credential_name="qa",
    provider="vertex_ai",
    project="my-project",
    project_number="123",
    region="us-central1",
)
AWS_KEYS: Final = {"aws_access_key_id": "id", "aws_secret_access_key": "secret"}
AZURE_KEYS: Final = {"tenant_id": "tenant", "client_id": "client", "client_secret": "secret"}
ACCOUNT: Final = {"type": "service_account", "client_email": "a@b.iam.gserviceaccount.com", "private_key": "key"}


def holding(values: Mapping[str, object] | None) -> Lookup:
    async def lookup(name: str) -> CredentialItem | None:
        assert name == "qa"
        if values is None:
            return None
        return CredentialItem(credential_name=name, credential_values=dict(values), credential_info={})

    return lookup


@pytest.mark.parametrize(
    ("source", "values", "expected"),
    [
        (
            AWS,
            {**AWS_KEYS, "aws_region_name": "eu-west-1", "api_key": "other"},
            {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "secret"},
        ),
        (
            AWS,
            {**AWS_KEYS, "aws_session_token": "token"},
            {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "secret", "AWS_SESSION_TOKEN": "token"},
        ),
        (
            AWS,
            {**AWS_KEYS, "aws_session_token": ""},
            {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "secret"},
        ),
        (
            AWS,
            {**AWS_KEYS, "aws_session_token": None},
            {"AWS_ACCESS_KEY_ID": "id", "AWS_SECRET_ACCESS_KEY": "secret"},
        ),
        (
            AZURE,
            AZURE_KEYS,
            {"AZURE_TENANT_ID": "tenant", "AZURE_CLIENT_ID": "client", "AZURE_CLIENT_SECRET": "secret"},
        ),
    ],
)
async def test_the_scan_gets_only_what_its_cloud_needs(
    source: DiscoverySource, values: Mapping[str, object], expected: Mapping[str, str]
) -> None:
    assert await environment(source, holding(values)) == expected


@pytest.mark.parametrize(
    ("source", "values"),
    [
        (AWS, None),
        (AWS, {}),
        (AWS, {"aws_access_key_id": "id"}),
        (AWS, {**AWS_KEYS, "aws_access_key_id": ""}),
        (AWS, {**AWS_KEYS, "aws_access_key_id": "  "}),
        (AWS, {**AWS_KEYS, "aws_access_key_id": None}),
        (AWS, {**AWS_KEYS, "aws_access_key_id": 7}),
        (AWS, {**AWS_KEYS, "aws_access_key_id": "a\x00b"}),
        (AWS, {**AWS_KEYS, "aws_secret_access_key": "os.environ/DISCOVERY_UNSET"}),
        (AWS, {**AWS_KEYS, "aws_session_token": "os.environ/DISCOVERY_UNSET"}),
        (AWS, {**AWS_KEYS, "aws_session_token": 7}),
        (AWS, AZURE_KEYS),
        (AZURE, AWS_KEYS),
        (AZURE, {"api_key": "key", "api_base": "https://finance.openai.azure.com"}),
        (VERTEX, AWS_KEYS),
        (VERTEX, {"vertex_credentials": "os.environ/DISCOVERY_UNSET"}),
        (VERTEX, {"vertex_credentials": "/nonexistent/key.json"}),
        (VERTEX, {"vertex_credentials": "{not json"}),
        (VERTEX, {"vertex_credentials": base64.b64encode(json.dumps(ACCOUNT).encode()).decode()}),
        (VERTEX, {"vertex_credentials": json.dumps({**ACCOUNT, "type": "authorized_user"})}),
        (VERTEX, {"vertex_credentials": json.dumps({"type": "external_account", "audience": "a"})}),
        (VERTEX, {"vertex_credentials": json.dumps({"client_email": "a@b", "private_key": "key"})}),
    ],
)
async def test_an_unusable_credential_is_refused(source: DiscoverySource, values: Mapping[str, object] | None) -> None:
    with pytest.raises(ValueError, match="Unknown credential"):
        await environment(source, holding(values))


@pytest.mark.parametrize("form", ["text", "path", "object"])
async def test_a_service_account_key_reaches_the_scan_as_json(form: str, tmp_path: Path) -> None:
    key_file: Final = tmp_path / "key.json"
    key_file.write_text(json.dumps(ACCOUNT))
    value: Final = {"text": json.dumps(ACCOUNT, indent=2), "path": str(key_file), "object": ACCOUNT}[form]
    selected: Final = await environment(VERTEX, holding({"vertex_credentials": value}))
    assert {name: json.loads(text) for name, text in selected.items()} == {"GOOGLE_SERVICE_ACCOUNT_JSON": ACCOUNT}


async def test_a_lookup_that_fails_is_unavailable_and_says_nothing_about_the_row(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm._logging import verbose_proxy_logger

    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    async def broken(name: str) -> CredentialItem | None:
        raise ConnectionError("row holds secret-value")

    with pytest.raises(Unavailable) as raised:
        await environment(AWS, broken)
    assert raised.value.__suppress_context__
    assert "ConnectionError" in caplog.text and "secret-value" not in caplog.text


async def test_a_lookup_that_hangs_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(credentials, "_LOOKUP_SECONDS", 0.05)

    async def hung(name: str) -> CredentialItem | None:
        await asyncio.Event().wait()
        return None

    with pytest.raises(Unavailable):
        await asyncio.wait_for(environment(AWS, hung), 2)


async def test_a_key_file_that_stalls_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    released: Final = threading.Event()

    def stalled(value: str) -> VertexCredentialsJson:
        released.wait(2)
        return VertexCredentialsJson(ACCOUNT, value)

    monkeypatch.setattr(credentials, "load_vertex_credentials_source", stalled)
    monkeypatch.setattr(credentials, "_LOOKUP_SECONDS", 0.05)
    try:
        with pytest.raises(Unavailable):
            await environment(VERTEX, holding({"vertex_credentials": "/mnt/key.json"}))
    finally:
        released.set()


async def test_stalled_key_files_leave_the_shared_threads_free(monkeypatch: pytest.MonkeyPatch) -> None:
    released: Final = threading.Event()

    def stalled(value: str) -> VertexCredentialsJson:
        released.wait(5)
        return VertexCredentialsJson(ACCOUNT, value)

    monkeypatch.setattr(credentials, "load_vertex_credentials_source", stalled)
    monkeypatch.setattr(credentials, "_LOOKUP_SECONDS", 0.05)
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    try:
        with pytest.raises(Unavailable):
            await environment(VERTEX, holding({"vertex_credentials": "/mnt/key.json"}))
        assert await asyncio.wait_for(asyncio.to_thread(str, 1), 1) == "1"
    finally:
        released.set()


@pytest.mark.parametrize("name", ["Finance Team / US", " padded ", "名前", "a" * 200])
def test_a_source_may_name_any_credential_litellm_accepts(name: str) -> None:
    assert DiscoverySource.model_validate({**AWS.model_dump(), "credential_name": name}).credential_name == name
