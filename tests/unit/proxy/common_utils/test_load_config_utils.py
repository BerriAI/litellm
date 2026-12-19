import _hashlib
import asyncio
import base64
import hmac
import logging
import os
import re
import stat
import threading
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock, mock_open, patch

import pytest
import yaml
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from litellm.proxy.common_utils.load_config_utils import (
    _remove_directory_created_by,
    LAST_GOOD_CONFIG_DIR_ENV,
    LAST_GOOD_CONFIG_KEY_ENV,
    FreshBucketConfig,
    LastGoodBucketConfigStore,
    RunningBucketConfig,
    export_last_good_bucket_config_store,
    gcs_config_bucket,
    get_config_from_bucket,
    get_config_from_bucket_or_last_good,
    last_good_bucket_config_store,
    save_last_good_bucket_config,
    save_synced_bucket_config,
    get_file_contents_from_s3,
    resolve_bucket_includes,
)
from tests._master_key import MASTER_KEY


class TestGetFileContentsFromS3:
    """Test suite for S3 config loading functionality."""

    @patch("boto3.client")
    @patch("yaml.safe_load")
    def test_get_file_contents_from_s3_no_temp_file_creation(
        self, mock_yaml_load, mock_boto3_client, monkeypatch
    ):
        """
        Test that get_file_contents_from_s3 doesn't create temporary files
        and uses yaml.safe_load directly on the S3 response content.

        Note: It's critical that yaml.safe_load is used

        Relevant issue/PR: https://github.com/BerriAI/litellm/pull/12078
        """
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test_access_key")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test_secret_key")
        monkeypatch.setenv("AWS_SESSION_TOKEN", "test_token")

        # Mock S3 client and response
        mock_s3_client = MagicMock()
        mock_boto3_client.return_value = mock_s3_client

        # Mock S3 response with YAML content
        yaml_content = """
        model_list:
          - model_name: gpt-3.5-turbo
            litellm_params:
              model: gpt-3.5-turbo
        """
        mock_response_body = MagicMock()
        mock_response_body.read.return_value = yaml_content.encode("utf-8")
        mock_s3_response = {"Body": mock_response_body}
        mock_s3_client.get_object.return_value = mock_s3_response

        # Mock yaml.safe_load to return parsed config
        expected_config = {
            "model_list": [
                {
                    "model_name": "gpt-3.5-turbo",
                    "litellm_params": {"model": "gpt-3.5-turbo"},
                }
            ]
        }
        mock_yaml_load.return_value = expected_config

        # Call the function
        bucket_name = "test-bucket"
        object_key = "config.yaml"
        result = get_file_contents_from_s3(bucket_name, object_key)

        # Assertions
        assert result == expected_config

        # Verify S3 client was created with correct credentials
        mock_boto3_client.assert_called_once_with(
            "s3",
            aws_access_key_id="test_access_key",
            aws_secret_access_key="test_secret_key",
            aws_session_token="test_token",
        )

        # Verify S3 get_object was called with correct parameters
        mock_s3_client.get_object.assert_called_once_with(
            Bucket=bucket_name, Key=object_key
        )

        # Verify the response body was read and decoded
        mock_response_body.read.assert_called_once()

        # Verify yaml.safe_load was called with the decoded content
        mock_yaml_load.assert_called_once_with(yaml_content)


class TestBucketConfigIncludes:

    @staticmethod
    def _bucket(objects):
        async def fetch(object_key):
            return objects.get(object_key)

        return fetch

    @pytest.mark.asyncio
    async def test_include_resolves_against_the_config_objects_prefix(self):
        merged = await resolve_bucket_includes(
            config={"include": ["model_config.yaml"], "general_settings": {"master_key": MASTER_KEY}},
            object_key="configs/prod/config.yaml",
            fetch=self._bucket(
                {"configs/prod/model_config.yaml": {"model_list": [{"model_name": "gpt-4o-mini"}]}}
            ),
        )

        assert merged == {
            "general_settings": {"master_key": MASTER_KEY},
            "model_list": [{"model_name": "gpt-4o-mini"}],
        }

    @pytest.mark.asyncio
    async def test_include_with_a_leading_slash_reads_from_the_bucket_root(self):
        merged = await resolve_bucket_includes(
            config={"include": ["/shared/models.yaml"]},
            object_key="configs/prod/config.yaml",
            fetch=self._bucket({"shared/models.yaml": {"model_list": [{"model_name": "shared"}]}}),
        )

        assert merged == {"model_list": [{"model_name": "shared"}]}

    @pytest.mark.asyncio
    async def test_include_walks_out_of_the_prefix_with_dot_dot(self):
        merged = await resolve_bucket_includes(
            config={"include": ["../shared/models.yaml"]},
            object_key="configs/prod/config.yaml",
            fetch=self._bucket({"configs/shared/models.yaml": {"model_list": [{"model_name": "shared"}]}}),
        )

        assert merged == {"model_list": [{"model_name": "shared"}]}

    @pytest.mark.asyncio
    async def test_included_configs_may_declare_further_includes(self):
        merged = await resolve_bucket_includes(
            config={"include": ["models.yaml"]},
            object_key="configs/config.yaml",
            fetch=self._bucket(
                {
                    "configs/models.yaml": {
                        "include": ["extra/more_models.yaml"],
                        "model_list": [{"model_name": "first"}],
                    },
                    "configs/extra/more_models.yaml": {"model_list": [{"model_name": "second"}]},
                }
            ),
        )

        assert merged == {"model_list": [{"model_name": "first"}, {"model_name": "second"}]}

    @pytest.mark.asyncio
    async def test_a_nested_include_resolves_against_the_object_that_declares_it(self):
        merged = await resolve_bucket_includes(
            config={"include": ["shared/models.yaml"]},
            object_key="configs/config.yaml",
            fetch=self._bucket(
                {
                    "configs/shared/models.yaml": {
                        "include": ["more_models.yaml"],
                        "model_list": [{"model_name": "first"}],
                    },
                    "configs/shared/more_models.yaml": {"model_list": [{"model_name": "second"}]},
                    "configs/more_models.yaml": {"model_list": [{"model_name": "wrong-prefix"}]},
                }
            ),
        )

        assert merged == {"model_list": [{"model_name": "first"}, {"model_name": "second"}]}

    @pytest.mark.asyncio
    async def test_an_object_pulled_in_twice_is_merged_once(self):
        merged = await resolve_bucket_includes(
            config={"include": ["a.yaml", "b.yaml"]},
            object_key="configs/config.yaml",
            fetch=self._bucket(
                {
                    "configs/a.yaml": {"include": ["shared.yaml"]},
                    "configs/b.yaml": {"include": ["./shared.yaml"]},
                    "configs/shared.yaml": {"model_list": [{"model_name": "shared"}]},
                }
            ),
        )

        assert merged == {"model_list": [{"model_name": "shared"}]}

    @pytest.mark.asyncio
    async def test_a_cycle_between_included_objects_terminates(self):
        merged = await asyncio.wait_for(
            resolve_bucket_includes(
                config={"include": ["a.yaml"]},
                object_key="configs/config.yaml",
                fetch=self._bucket(
                    {
                        "configs/a.yaml": {"include": ["b.yaml"], "model_list": [{"model_name": "from-a"}]},
                        "configs/b.yaml": {"include": ["a.yaml"], "model_list": [{"model_name": "from-b"}]},
                    }
                ),
            ),
            timeout=10,
        )

        assert merged == {"model_list": [{"model_name": "from-a"}, {"model_name": "from-b"}]}

    @pytest.mark.asyncio
    async def test_list_values_are_extended_and_other_values_are_overridden(self):
        merged = await resolve_bucket_includes(
            config={
                "include": ["models.yaml"],
                "model_list": [{"model_name": "from-root"}],
                "litellm_settings": {"drop_params": True},
            },
            object_key="config.yaml",
            fetch=self._bucket(
                {
                    "models.yaml": {
                        "model_list": [{"model_name": "from-include"}],
                        "litellm_settings": {"num_retries": 3},
                    }
                }
            ),
        )

        assert merged == {
            "model_list": [{"model_name": "from-root"}, {"model_name": "from-include"}],
            "litellm_settings": {"num_retries": 3},
        }

    @pytest.mark.asyncio
    async def test_a_missing_included_object_fails_loudly_with_its_key(self):
        with pytest.raises(FileNotFoundError, match=re.escape("configs/prod/model_config.yaml")):
            await resolve_bucket_includes(
                config={"include": ["model_config.yaml"]},
                object_key="configs/prod/config.yaml",
                fetch=self._bucket({}),
            )

    @pytest.mark.asyncio
    async def test_a_non_list_include_fails_loudly(self):
        with pytest.raises(ValueError, match="'include' must be a list of file paths"):
            await resolve_bucket_includes(
                config={"include": "model_config.yaml"},
                object_key="config.yaml",
                fetch=self._bucket({}),
            )

    @pytest.mark.asyncio
    async def test_get_config_from_bucket_merges_includes_over_s3(self, monkeypatch):
        objects = {
            "lit6982/config.yaml": {
                "include": ["model_config.yaml"],
                "general_settings": {"master_key": MASTER_KEY},
            },
            "lit6982/model_config.yaml": {"model_list": [{"model_name": "included-model"}]},
        }
        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.s3_object_reader",
            lambda bucket_name: objects.get,
        )

        config = await get_config_from_bucket(
            bucket_type="s3", bucket_name="litellm-configs", object_key="lit6982/config.yaml"
        )

        assert config == {
            "general_settings": {"master_key": MASTER_KEY},
            "model_list": [{"model_name": "included-model"}],
        }

    @pytest.mark.asyncio
    async def test_the_blocking_s3_work_runs_off_the_event_loop_thread(self, monkeypatch):
        loop_thread = threading.current_thread()
        threads = []

        def build_reader(bucket_name):
            threads.append(threading.current_thread())

            def read(object_key):
                threads.append(threading.current_thread())
                return {"model_list": [{"model_name": "a-model"}]}

            return read

        monkeypatch.setattr("litellm.proxy.common_utils.load_config_utils.s3_object_reader", build_reader)

        await get_config_from_bucket(bucket_type="s3", bucket_name="litellm-configs", object_key="config.yaml")

        assert len(threads) == 2 and loop_thread not in threads

    @pytest.mark.asyncio
    async def test_one_s3_client_serves_the_whole_include_tree(self, monkeypatch):
        objects = {
            "lit6982/config.yaml": {"include": ["model_config.yaml"]},
            "lit6982/model_config.yaml": {"model_list": [{"model_name": "included-model"}]},
        }
        readers = []

        def build_reader(bucket_name):
            requested = []
            readers.append(requested)

            def read(object_key):
                requested.append(object_key)
                return objects.get(object_key)

            return read

        monkeypatch.setattr("litellm.proxy.common_utils.load_config_utils.s3_object_reader", build_reader)

        await get_config_from_bucket(
            bucket_type="s3", bucket_name="litellm-configs", object_key="lit6982/config.yaml"
        )

        assert readers == [["lit6982/config.yaml", "lit6982/model_config.yaml"]]

    @pytest.mark.asyncio
    async def test_an_empty_included_object_merges_as_an_empty_config(self, monkeypatch):
        objects = {
            "lit6982/config.yaml": "include:\n  - empty.yaml\nmodel_list:\n  - model_name: only-model\n",
            "lit6982/empty.yaml": "",
        }

        class FakeGCSBucket:
            async def download_gcs_object(self, object_key):
                return objects[object_key].encode("utf-8")

        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.gcs_config_bucket",
            lambda bucket_name: FakeGCSBucket(),
        )

        config = await get_config_from_bucket(
            bucket_type="gcs", bucket_name="litellm-configs", object_key="lit6982/config.yaml"
        )

        assert config == {"model_list": [{"model_name": "only-model"}]}

    @pytest.mark.asyncio
    async def test_get_config_from_bucket_merges_includes_over_gcs(self, monkeypatch):
        objects = {
            "lit6982/config.yaml": {
                "include": ["model_config.yaml"],
                "general_settings": {"master_key": MASTER_KEY},
            },
            "lit6982/model_config.yaml": {"model_list": [{"model_name": "included-model"}]},
        }

        buckets = []

        class FakeGCSBucket:
            def __init__(self):
                self.requested = []
                buckets.append(self)

            async def download_gcs_object(self, object_key):
                self.requested.append(object_key)
                return yaml.dump(objects[object_key]).encode("utf-8")

        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.gcs_config_bucket",
            lambda bucket_name: FakeGCSBucket(),
        )

        config = await get_config_from_bucket(
            bucket_type="gcs", bucket_name="litellm-configs", object_key="lit6982/config.yaml"
        )

        assert config == {
            "general_settings": {"master_key": MASTER_KEY},
            "model_list": [{"model_name": "included-model"}],
        }
        assert [bucket.requested for bucket in buckets] == [
            ["lit6982/config.yaml", "lit6982/model_config.yaml"]
        ]

    @pytest.mark.asyncio
    async def test_get_config_from_bucket_returns_none_when_the_root_object_is_missing(self, monkeypatch):
        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.s3_object_reader",
            lambda bucket_name: (lambda object_key: None),
        )

        assert (
            await get_config_from_bucket(
                bucket_type="s3", bucket_name="litellm-configs", object_key="missing.yaml"
            )
            is None
        )

    @pytest.mark.asyncio
    async def test_an_object_pulled_in_twice_is_read_once(self):
        objects = {
            "configs/a.yaml": {"include": ["shared.yaml"]},
            "configs/b.yaml": {"include": ["./shared.yaml"]},
            "configs/shared.yaml": {"model_list": [{"model_name": "shared"}]},
        }
        requested = []

        async def fetch(object_key):
            requested.append(object_key)
            return objects.get(object_key)

        await resolve_bucket_includes(
            config={"include": ["a.yaml", "b.yaml"]},
            object_key="configs/config.yaml",
            fetch=fetch,
        )

        assert requested == ["configs/a.yaml", "configs/b.yaml", "configs/shared.yaml"]

    @pytest.mark.asyncio
    async def test_an_empty_root_object_does_not_boot_an_empty_proxy(self, monkeypatch):
        class FakeGCSBucket:
            async def download_gcs_object(self, object_key):
                return b""

        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.gcs_config_bucket",
            lambda bucket_name: FakeGCSBucket(),
        )

        config = await get_config_from_bucket(
            bucket_type="gcs", bucket_name="litellm-configs", object_key="lit6982/config.yaml"
        )

        assert config is None

    @pytest.mark.asyncio
    async def test_an_object_that_is_not_valid_yaml_is_reported_as_a_yaml_error(self, monkeypatch, caplog):
        class FakeGCSBucket:
            async def download_gcs_object(self, object_key):
                return b"model_list: [\n"

        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.gcs_config_bucket",
            lambda bucket_name: FakeGCSBucket(),
        )

        with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
            config = await get_config_from_bucket(
                bucket_type="gcs", bucket_name="litellm-configs", object_key="lit6982/config.yaml"
            )

        assert config is None
        assert [
            record
            for record in caplog.records
            if "not valid YAML" in record.getMessage() and "lit6982/config.yaml" in record.getMessage()
        ]


def _store(directory):
    return LastGoodBucketConfigStore(directory=str(directory), cipher=Fernet(Fernet.generate_key()))


_FIPS_SALT_KEY: Final = "sk-" + bytes(range(32)).hex()
_OTHER_BOOT_KEY: Final = base64.urlsafe_b64encode(bytes(range(32))).decode()
_needs_shared_openssl: Final = pytest.mark.skipif(
    not hasattr(_hashlib, "__file__"), reason="this Python links OpenSSL statically, out of ctypes reach"
)


class TestLastGoodBucketConfig:
    @staticmethod
    def _serve(monkeypatch, objects):
        monkeypatch.setattr(
            "litellm.proxy.common_utils.load_config_utils.s3_object_reader",
            lambda bucket_name: (lambda object_key: objects.get(object_key)),
        )

    @staticmethod
    async def _read(store):
        read = await get_config_from_bucket_or_last_good(
            bucket_type="s3",
            bucket_name="litellm-configs",
            object_key="configs/config.yaml",
            last_good=store,
        )
        if isinstance(read, FreshBucketConfig) and store is not None:
            save_last_good_bucket_config(store, read)
        return None if read is None else read.config

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outage",
        [
            pytest.param({}, id="root-object-deleted"),
            pytest.param({"configs/config.yaml": {"include": ["models.yaml"]}}, id="included-object-deleted"),
            pytest.param({"configs/config.yaml": ["not", "a", "mapping"]}, id="root-object-not-a-mapping"),
            pytest.param({"configs/config.yaml": {}}, id="root-object-emptied"),
        ],
    )
    async def test_a_failed_read_starts_from_the_config_the_instance_last_loaded(self, monkeypatch, tmp_path, outage):
        objects = {
            "configs/config.yaml": {"include": ["models.yaml"], "general_settings": {"master_key": MASTER_KEY}},
            "configs/models.yaml": {"model_list": [{"model_name": "included-model"}]},
        }
        self._serve(monkeypatch, objects)
        store = _store(tmp_path)
        loaded = await self._read(store)
        objects.clear()
        objects.update(outage)

        assert await self._read(store) == loaded == {
            "general_settings": {"master_key": MASTER_KEY},
            "model_list": [{"model_name": "included-model"}],
        }

    @pytest.mark.asyncio
    async def test_the_saved_config_follows_the_latest_good_read(self, monkeypatch, tmp_path):
        objects = {"configs/config.yaml": {"model_list": [{"model_name": "first"}]}}
        self._serve(monkeypatch, objects)
        store = _store(tmp_path)
        await self._read(store)
        objects["configs/config.yaml"] = {"model_list": [{"model_name": "second"}]}
        await self._read(store)
        objects.clear()

        assert await self._read(store) == {"model_list": [{"model_name": "second"}]}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("newest_saved_first", [True, False])
    async def test_a_save_from_an_older_read_never_replaces_a_newer_one(
        self, monkeypatch, tmp_path, newest_saved_first
    ):
        store = _store(tmp_path)
        older = FreshBucketConfig({"model_list": [{"model_name": "older"}]}, read_started_ns=1)
        newer = FreshBucketConfig({"model_list": [{"model_name": "newer"}]}, read_started_ns=2)
        for read in (newer, older) if newest_saved_first else (older, newer):
            save_last_good_bucket_config(store, read)
        self._serve(monkeypatch, {})

        assert await self._read(store) == {"model_list": [{"model_name": "newer"}]}
        assert len(list(tmp_path.iterdir())) == 1

    @pytest.mark.asyncio
    async def test_the_fallback_keeps_the_key_order_that_decides_callback_order(self, monkeypatch, tmp_path):
        litellm_settings = {"guardrails": ["guard"], "callbacks": ["my_callback"], "cache": True}
        objects = {"configs/config.yaml": {"model_list": [], "litellm_settings": litellm_settings}}
        self._serve(monkeypatch, objects)
        store = _store(tmp_path)
        await self._read(store)
        objects.clear()

        fallback = await self._read(store)

        assert list(fallback) == ["model_list", "litellm_settings"]
        assert list(fallback["litellm_settings"]) == ["guardrails", "callbacks", "cache"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("other_settings", ["{}", "model_group_alias: {2026-01-01: dated-model}"])
    async def test_a_runtime_read_that_only_reorders_the_config_replaces_the_saved_order(
        self, monkeypatch, tmp_path, other_settings
    ):
        store = _store(tmp_path)
        other = yaml.safe_load(other_settings)
        loaded = {**other, "litellm_settings": {"guardrails": ["guard"], "callbacks": ["my_callback"]}}
        reordered = {**other, "litellm_settings": {"callbacks": ["my_callback"], "guardrails": ["guard"]}}
        save_last_good_bucket_config(store, FreshBucketConfig(loaded, read_started_ns=1))

        save_synced_bucket_config(store, RunningBucketConfig(loaded), FreshBucketConfig(reordered, read_started_ns=2))

        self._serve(monkeypatch, {})
        assert list((await self._read(store))["litellm_settings"]) == ["callbacks", "guardrails"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "changed_models",
        [
            [{"model_name": "a-model", "litellm_params": {"max_retries": True}}, {"model_name": "b-model"}],
            [{"model_name": "a-model", "litellm_params": {"max_retries": 1}}],
        ],
    )
    async def test_a_runtime_read_that_changes_the_model_list_replaces_the_saved_copy(
        self, monkeypatch, tmp_path, changed_models
    ):
        store = _store(tmp_path)
        models = [{"model_name": "a-model", "litellm_params": {"max_retries": 1}}, {"model_name": "b-model"}]
        loaded = {"model_list": models}
        changed = {"model_list": changed_models}
        save_last_good_bucket_config(store, FreshBucketConfig(loaded, read_started_ns=1))

        save_synced_bucket_config(store, RunningBucketConfig(loaded), FreshBucketConfig(changed, read_started_ns=2))

        self._serve(monkeypatch, {})
        assert repr(await self._read(store)) == repr(changed)

    @pytest.mark.asyncio
    async def test_a_config_with_a_date_key_is_saved_again_only_when_it_changes(self, monkeypatch, tmp_path):
        store = _store(tmp_path)
        loaded = yaml.safe_load("model_group_alias:\n  2026-01-01: dated-model\n")
        changed = yaml.safe_load("model_group_alias:\n  2026-01-01: other-model\n")
        save_last_good_bucket_config(store, FreshBucketConfig(loaded, read_started_ns=1))
        saved_before = sorted(os.listdir(tmp_path))

        save_synced_bucket_config(store, RunningBucketConfig(loaded), FreshBucketConfig(dict(loaded), 2))
        assert sorted(os.listdir(tmp_path)) == saved_before

        save_synced_bucket_config(store, RunningBucketConfig(loaded), FreshBucketConfig(changed, read_started_ns=3))
        self._serve(monkeypatch, {})
        assert await self._read(store) == changed

    @pytest.mark.asyncio
    async def test_a_worker_whose_saved_copy_is_replaced_while_it_reads_starts_from_the_newer_one(
        self, monkeypatch, tmp_path
    ):
        store = _store(tmp_path)
        save_last_good_bucket_config(store, FreshBucketConfig({"model_list": [{"model_name": "older"}]}, 1))
        listed_before_the_replacement = [os.listdir(tmp_path)]
        save_last_good_bucket_config(store, FreshBucketConfig({"model_list": [{"model_name": "newer"}]}, 2))
        listdir = os.listdir
        monkeypatch.setattr(
            os,
            "listdir",
            lambda path: listed_before_the_replacement.pop()
            if path == str(tmp_path) and listed_before_the_replacement
            else listdir(path),
        )
        self._serve(monkeypatch, {})

        assert await self._read(store) == {"model_list": [{"model_name": "newer"}]}

    @pytest.mark.asyncio
    async def test_a_cold_boot_with_nothing_saved_still_fails(self, monkeypatch, tmp_path):
        self._serve(monkeypatch, {"configs/config.yaml": ["not", "a", "mapping"]})

        assert await get_config_from_bucket_or_last_good(
            bucket_type="s3", bucket_name="litellm-configs", object_key="missing.yaml", last_good=_store(tmp_path)
        ) is None
        with pytest.raises(ValueError, match="not a YAML mapping"):
            await self._read(_store(tmp_path))

    @pytest.mark.asyncio
    async def test_without_a_store_a_failed_read_still_fails(self, monkeypatch, tmp_path):
        objects = {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}}
        self._serve(monkeypatch, objects)
        await self._read(_store(tmp_path))
        objects.clear()

        assert await self._read(None) is None

    @pytest.mark.asyncio
    async def test_a_config_that_cannot_be_saved_is_still_served(self, monkeypatch, tmp_path):
        self._serve(monkeypatch, {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}})

        assert await self._read(_store(tmp_path / "removed")) == {"model_list": [{"model_name": "a-model"}]}

    @pytest.mark.asyncio
    async def test_the_saved_config_is_unreadable_on_disk_and_to_another_boot(self, monkeypatch, tmp_path):
        objects = {"configs/config.yaml": {"model_list": [{"litellm_params": {"api_key": "<API_KEY_IN_BUCKET>"}}]}}
        self._serve(monkeypatch, objects)
        await self._read(_store(tmp_path))
        objects.clear()

        assert [b"<API_KEY_IN_BUCKET>" in saved.read_bytes() for saved in tmp_path.iterdir()] == [False]
        assert await self._read(_store(tmp_path)) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "corrupt",
        [
            pytest.param(lambda store: b"- not\n- a mapping\n", id="not-encrypted"),
            pytest.param(lambda store: store.cipher.encrypt(b"- not\n- a mapping\n"), id="not-a-mapping"),
            pytest.param(lambda store: store.cipher.encrypt(b"model_list: [\n"), id="not-yaml"),
        ],
    )
    async def test_a_corrupted_saved_config_reads_as_nothing_saved(self, monkeypatch, tmp_path, corrupt):
        objects = {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}}
        self._serve(monkeypatch, objects)
        store = _store(tmp_path)
        await self._read(store)
        for saved in tmp_path.iterdir():
            saved.write_bytes(corrupt(store))
        objects.clear()

        assert await self._read(store) is None

    @pytest.mark.asyncio
    async def test_a_saved_config_that_cannot_be_opened_reads_as_nothing_saved(self, monkeypatch, tmp_path):
        self._serve(monkeypatch, {})
        (tmp_path / f"config-{1:020d}.yaml").mkdir()

        assert await self._read(_store(tmp_path)) is None

    @pytest.mark.asyncio
    async def test_a_config_that_cannot_be_written_keeps_the_previous_one(self, monkeypatch, tmp_path):
        store = _store(tmp_path)
        save_last_good_bucket_config(store, FreshBucketConfig({"model_list": [{"model_name": "a-model"}]}, 1))

        save_last_good_bucket_config(store, FreshBucketConfig({"model_list": [{"model_name": object()}]}, 2))

        self._serve(monkeypatch, {})
        assert [saved.name for saved in tmp_path.iterdir()] == [f"config-{1:020d}.yaml"]
        assert await self._read(store) == {"model_list": [{"model_name": "a-model"}]}

    def test_a_save_that_cannot_replace_the_saved_file_leaves_no_partial_file(self, tmp_path):
        (tmp_path / f"config-{1:020d}.yaml").mkdir()
        read = FreshBucketConfig({"model_list": [{"model_name": "a-model"}]}, read_started_ns=1)

        save_last_good_bucket_config(_store(tmp_path), read)

        assert [saved.name for saved in tmp_path.iterdir()] == [f"config-{1:020d}.yaml"]

    @pytest.mark.asyncio
    async def test_a_worker_reads_what_another_worker_of_its_boot_saved(self, monkeypatch):
        environ = {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}
        exported = export_last_good_bucket_config_store(environ)
        objects = {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}}
        self._serve(monkeypatch, objects)
        await self._read(last_good_bucket_config_store(dict(environ)))
        objects.clear()

        assert exported is not None and exported.directory == environ[LAST_GOOD_CONFIG_DIR_ENV]
        assert await self._read(last_good_bucket_config_store(dict(environ))) == {
            "model_list": [{"model_name": "a-model"}]
        }

    @_needs_shared_openssl
    @pytest.mark.usefixtures("fips_mode")
    @pytest.mark.asyncio
    async def test_a_fips_build_seals_the_saved_copy_with_the_fips_provider_under_a_key_from_the_salt_key(
        self, monkeypatch
    ):
        monkeypatch.setenv("LITELLM_SALT_KEY", _FIPS_SALT_KEY)
        monkeypatch.setattr(os, "urandom", bytes)
        environ = {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}
        export_last_good_bucket_config_store(environ)
        objects = {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}}
        self._serve(monkeypatch, objects)
        await self._read(last_good_bucket_config_store(dict(environ)))
        objects.clear()

        assert await self._read(last_good_bucket_config_store(dict(environ))) == {
            "model_list": [{"model_name": "a-model"}]
        }
        boot_key = environ[LAST_GOOD_CONFIG_KEY_ENV]
        assert boot_key != base64.urlsafe_b64encode(bytes(32)).decode()
        [saved] = Path(environ[LAST_GOOD_CONFIG_DIR_ENV]).glob("config-*.yaml")
        sealed = saved.read_bytes()
        fixed_input = (
            (1).to_bytes(4, "big")
            + b"litellm-last-good-bucket-config:aes-256-gcm:\x00"
            + boot_key.encode()
            + (256).to_bytes(4, "big")
        )
        key = hmac.digest(_FIPS_SALT_KEY.encode(), fixed_input, "sha256")
        assert yaml.safe_load(AESGCM(key).decrypt(sealed[:12], sealed[12:], None)) == {
            "model_list": [{"model_name": "a-model"}]
        }
        assert sealed[:12] != bytes(12)

    @_needs_shared_openssl
    @pytest.mark.usefixtures("fips_mode")
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("salt_key", "store_env"),
        [
            pytest.param("sk-" + bytes(range(1, 33)).hex(), {}, id="another-salt-key"),
            pytest.param(_FIPS_SALT_KEY, {LAST_GOOD_CONFIG_KEY_ENV: _OTHER_BOOT_KEY}, id="another-boot-key"),
        ],
    )
    async def test_a_fips_copy_reads_back_only_under_the_salt_key_and_boot_key_that_sealed_it(
        self, monkeypatch, salt_key, store_env
    ):
        monkeypatch.setenv("LITELLM_SALT_KEY", _FIPS_SALT_KEY)
        environ = {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}
        export_last_good_bucket_config_store(environ)
        objects = {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}}
        self._serve(monkeypatch, objects)
        await self._read(last_good_bucket_config_store(dict(environ)))
        objects.clear()
        monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)

        assert await self._read(last_good_bucket_config_store({**environ, **store_env})) is None

    @_needs_shared_openssl
    @pytest.mark.usefixtures("fips_mode")
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cannot_seal",
        [
            pytest.param(lambda monkeypatch: None, id="no-salt-key"),
            pytest.param(
                lambda monkeypatch: (
                    monkeypatch.setenv("LITELLM_SALT_KEY", _FIPS_SALT_KEY),
                    monkeypatch.setattr(
                        "litellm.proxy.common_utils.load_config_utils.fips_seal_with_derived_key",
                        lambda *args: None,
                    ),
                ),
                id="provider-cannot-encrypt",
            ),
        ],
    )
    async def test_a_fips_worker_that_cannot_seal_keeps_its_fresh_config_and_saves_nothing(
        self, monkeypatch, tmp_path, cannot_seal
    ):
        cannot_seal(monkeypatch)
        store = last_good_bucket_config_store(
            {LAST_GOOD_CONFIG_DIR_ENV: str(tmp_path), LAST_GOOD_CONFIG_KEY_ENV: _OTHER_BOOT_KEY}
        )
        self._serve(monkeypatch, {"configs/config.yaml": {"model_list": [{"model_name": "a-model"}]}})

        assert await self._read(store) == {"model_list": [{"model_name": "a-model"}]}
        assert list(tmp_path.iterdir()) == []

    def test_each_boot_exports_its_own_private_directory_and_key(self):
        first = {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}
        second = {
            "LITELLM_CONFIG_BUCKET_NAME": "litellm-configs",
            LAST_GOOD_CONFIG_DIR_ENV: "/tmp/left-behind",
            LAST_GOOD_CONFIG_KEY_ENV: Fernet.generate_key().decode(),
        }
        preset_key = second[LAST_GOOD_CONFIG_KEY_ENV]

        export_last_good_bucket_config_store(first)
        export_last_good_bucket_config_store(second)

        directories = (first[LAST_GOOD_CONFIG_DIR_ENV], second[LAST_GOOD_CONFIG_DIR_ENV])
        assert directories[0] != directories[1] and "/tmp/left-behind" not in directories
        assert len({first[LAST_GOOD_CONFIG_KEY_ENV], second[LAST_GOOD_CONFIG_KEY_ENV], preset_key}) == 3
        assert all(stat.S_IMODE(os.stat(directory).st_mode) == 0o700 for directory in directories)

    @pytest.mark.parametrize(
        "environ",
        [
            pytest.param({LAST_GOOD_CONFIG_DIR_ENV: "/tmp/last-good"}, id="no-key"),
            pytest.param({LAST_GOOD_CONFIG_KEY_ENV: Fernet.generate_key().decode()}, id="no-directory"),
            pytest.param({LAST_GOOD_CONFIG_DIR_ENV: "/tmp/last-good", LAST_GOOD_CONFIG_KEY_ENV: "x"}, id="bad-key"),
        ],
    )
    def test_a_worker_without_a_usable_store_gets_none(self, environ):
        assert last_good_bucket_config_store(environ) is None

    def test_a_proxy_without_a_bucket_config_exports_no_store(self):
        environ = {"LITELLM_CONFIG_BUCKET_OBJECT_KEY": "config.yaml"}

        assert export_last_good_bucket_config_store(environ) is None
        assert environ == {"LITELLM_CONFIG_BUCKET_OBJECT_KEY": "config.yaml"}

    def test_a_host_without_a_usable_temp_directory_still_boots(self, monkeypatch):
        def no_temp_directory(prefix):
            raise PermissionError("read-only file system")

        monkeypatch.setattr("tempfile.mkdtemp", no_temp_directory)
        environ = {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}

        assert export_last_good_bucket_config_store(environ) is None
        assert environ == {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}

    def test_only_the_process_that_created_the_directory_removes_it(self, tmp_path):
        directory = tmp_path / "last-good"
        directory.mkdir()

        _remove_directory_created_by(os.getpid() + 1, str(directory))
        assert directory.is_dir()

        _remove_directory_created_by(os.getpid(), str(directory))
        assert not directory.exists()


class TestGCSConfigBucketClient:
    @pytest.mark.asyncio
    async def test_reading_a_config_from_gcs_does_not_need_an_enterprise_license(self, monkeypatch):
        monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", False)

        bucket = gcs_config_bucket("litellm-configs")

        assert bucket is not None
        assert bucket.BUCKET_NAME == "litellm-configs"

    @pytest.mark.asyncio
    async def test_reading_a_config_from_gcs_starts_no_background_task(self, monkeypatch):
        monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
        running_before = asyncio.all_tasks()

        gcs_config_bucket("litellm-configs")

        assert asyncio.all_tasks() - running_before == set()
