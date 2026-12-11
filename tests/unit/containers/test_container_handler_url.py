import json
from pathlib import Path
from typing import Final

import pytest

from litellm.llms.custom_httpx import container_handler
from litellm.llms.custom_httpx.container_handler import _build_url, _get_endpoint_config


def test_endpoint_config_accepts_omitted_optional_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint: Final = {
        "name": "list_containers",
        "async_name": "alist_containers",
        "path": "/containers",
        "method": "GET",
    }
    config_dir: Final = tmp_path / "containers"
    config_dir.mkdir()
    (config_dir / "endpoints.json").write_text(json.dumps({"endpoints": [endpoint]}), encoding="utf-8")
    monkeypatch.setattr(container_handler, "__file__", str(tmp_path / "llms/custom_httpx/container_handler.py"))

    assert _get_endpoint_config("alist_containers") == endpoint


def test_build_url_encodes_path_params_and_preserves_query():
    url = _build_url(
        api_base="https://example.com/v1/containers?api-version=v1",
        path_template="/containers/{container_id}/files/{file_id}/content",
        path_params={
            "container_id": "../../containers/other",
            "file_id": "file?download=1#frag",
        },
    )

    assert (
        url
        == "https://example.com/v1/containers/..%2F..%2Fcontainers%2Fother/files/file%3Fdownload%3D1%23frag/content?api-version=v1"
    )


def test_build_url_rejects_dot_segment_path_param():
    with pytest.raises(ValueError, match="container_id cannot be a dot path segment"):
        _build_url(
            api_base="https://example.com/v1/containers",
            path_template="/containers/{container_id}",
            path_params={"container_id": ".."},
        )
