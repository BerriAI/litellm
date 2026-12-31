import json
from collections.abc import Iterator, Mapping
from typing import Final
from urllib.parse import urlsplit

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = pytest.mark.timeout(240)

MODEL: Final = "upload-target-model"
BATCH_LINE: Final = json.dumps(
    {
        "custom_id": "r1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": MODEL, "messages": [{"role": "user", "content": "one"}]},
    }
).encode()


def _files_backend(request: Request) -> Reply:
    if request.method == "POST" and urlsplit(request.target).path == "/v1/files":
        return Reply(
            body=json.dumps(
                {
                    "id": "file-upstream",
                    "object": "file",
                    "bytes": len(BATCH_LINE),
                    "created_at": 1700000000,
                    "filename": "batch.jsonl",
                    "purpose": "batch",
                    "status": "processed",
                }
            ).encode()
        )
    return Reply(status=404, body=b'{"error": {"message": "unscripted"}}')


@pytest.fixture(scope="module")
def probed_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Wire, Wire]]:
    tmp_path: Final = tmp_path_factory.mktemp("file-upload-pre-call-hook")
    with (
        wire_server(_files_backend) as provider,
        wire_server(lambda request: Reply()) as sink,
        gateway_from_environment() as rig,
    ):
        config: Final = tmp_path / "file-upload-pre-call-hook.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": MODEL,
                            "litellm_params": {
                                "model": "openai/gpt-4o-mini",
                                "api_base": provider.url + "/v1",
                                "api_key": "synthetic-provider-key",
                            },
                        }
                    ],
                    "litellm_settings": {"callbacks": ["integration._support.upload_target_probe.probe"]},
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_model_info_refresh": True,
                    },
                }
            )
        )
        with owned_proxy(
            rig, tmp_path, {"UPLOAD_TARGET_PROBE_URL": sink.url, "STORE_MODEL_IN_DB": "False"}, config=config, workers=2
        ) as proxy:
            yield proxy, provider, sink


@pytest.mark.parametrize(
    ("fields", "params"),
    [({"target_model_names": MODEL}, {}), ({"model": MODEL}, {}), ({}, {"model": MODEL})],
    ids=["target_model_names_form", "model_form", "model_query"],
)
def test_file_upload_pre_call_hook_sees_the_model_the_upload_targets(
    probed_proxy: tuple[Gateway, Wire, Wire], fields: Mapping[str, str], params: Mapping[str, str]
) -> None:
    proxy, provider, sink = probed_proxy
    provider.drain()
    sink.drain()

    response: Final = proxy.client.post(
        "/v1/files",
        params=params,
        data={"purpose": "batch", **fields},
        files={"file": ("batch.jsonl", BATCH_LINE, "application/jsonl")},
        headers={"Authorization": f"Bearer {proxy.key}"},
    )

    assert response.status_code == 200, response.text
    (seen,) = eventually(sink.drain, bool, seconds=20)
    assert json.loads(seen.body) == {"model": None, "target_model_names": [MODEL]}
    (upload,) = (request for request in provider.drain() if urlsplit(request.target).path == "/v1/files")
    assert b"target_model_names" not in upload.body
