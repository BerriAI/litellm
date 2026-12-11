import pytest

from botocore.exceptions import ClientError

from litellm.llms.base_llm.files.s3_storage_backend import S3StorageBackend, S3StorageSettings, s3_client
from tests.unit.llms.base_llm.files.fake_s3 import FAKE_S3_ENDPOINT, fake_s3


def _backend(bucket: str = "pages") -> S3StorageBackend:
    return S3StorageBackend(
        S3StorageSettings(bucket=bucket, region="us-east-1", endpoint_url=FAKE_S3_ENDPOINT, prefix="artifacts/")
    )


@pytest.mark.asyncio
async def test_uploaded_file_is_stored_under_the_prefix_and_reads_back(monkeypatch):
    with fake_s3(monkeypatch) as objects:
        url = await _backend().upload_file(
            b"<p>hi</p>", "a1.html", "text/html", file_naming_strategy="original_filename"
        )

        assert url == "s3://pages/artifacts/a1.html"
        assert objects == {"pages/artifacts/a1.html": b"<p>hi</p>"}
        assert await _backend().download_file(url) == b"<p>hi</p>"


@pytest.mark.asyncio
async def test_uuid_naming_keeps_the_extension_and_drops_the_original_name(monkeypatch):
    with fake_s3(monkeypatch) as objects:
        url = await _backend().upload_file(b"x", "report.html", "text/html")

        (key,) = objects
        assert url == f"s3://{key}"
        assert key.startswith("pages/artifacts/") and key.endswith(".html") and "report" not in key


@pytest.mark.asyncio
async def test_deleted_file_is_gone_and_reading_it_fails(monkeypatch):
    with fake_s3(monkeypatch) as objects:
        url = await _backend().upload_file(b"x", "a1.html", "text/html", file_naming_strategy="original_filename")
        await _backend().delete_file(url)

        assert objects == {}
        with pytest.raises(ClientError, match="NoSuchKey"):
            await _backend().download_file(url)


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["s3://other-bucket/artifacts/a1.html", "https://pages/artifacts/a1.html", "a1.html"])
async def test_url_outside_the_configured_bucket_is_refused_before_any_request(monkeypatch, url):
    with fake_s3(monkeypatch) as objects:
        objects["other-bucket/artifacts/a1.html"] = b"secret"

        with pytest.raises(ValueError, match="configured S3 bucket"):
            await _backend().download_file(url)
        with pytest.raises(ValueError, match="configured S3 bucket"):
            await _backend().delete_file(url)
        assert objects == {"other-bucket/artifacts/a1.html": b"secret"}


@pytest.mark.parametrize(
    ("settings", "addressing"),
    [
        (S3StorageSettings(bucket="pages", region="us-west-2"), "auto"),
        (S3StorageSettings(bucket="pages", region="us-west-2", endpoint_url="https://r2.example"), "path"),
    ],
)
def test_the_sdk_client_is_built_once_for_the_configured_region_and_addresses_a_custom_endpoint_by_path(
    monkeypatch, settings, addressing
):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-" + "secret")

    client = s3_client(settings)

    assert (client.meta.region_name, client.meta.config.s3["addressing_style"]) == ("us-west-2", addressing)
    assert settings.endpoint_url is None or client.meta.endpoint_url == settings.endpoint_url
    assert s3_client(settings) is client
