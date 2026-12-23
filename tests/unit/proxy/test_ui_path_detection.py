"""Which directory the Admin UI is served from, and when an export already has its routes laid out."""

import logging
from pathlib import Path
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm._logging import verbose_proxy_logger
from litellm.proxy import ui_static


def _export(directory: Path, marker: str) -> Path:
    directory.mkdir(parents=True)
    (directory / "index.html").write_text(marker)
    (directory / "_next").mkdir()
    return directory


@pytest.fixture
def packaged_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    packaged: Final = _export(tmp_path / "packaged", "packaged")
    monkeypatch.setattr(ui_static, "_PACKAGED_UI_PATH", str(packaged))
    monkeypatch.delenv("LITELLM_NON_ROOT", raising=False)
    monkeypatch.delenv("LITELLM_UI_PATH", raising=False)
    return packaged


def test_the_packaged_ui_is_served_by_default(packaged_ui: Path) -> None:
    assert ui_static._select_ui_path() == str(packaged_ui)


def test_a_populated_custom_path_is_served_as_is(
    packaged_ui: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom: Final = _export(tmp_path / "custom", "custom")
    monkeypatch.setenv("LITELLM_UI_PATH", str(custom))

    assert ui_static._select_ui_path() == str(custom)
    assert (custom / "index.html").read_text() == "custom"


def test_an_empty_custom_path_is_filled_from_the_packaged_ui(
    packaged_ui: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom: Final = tmp_path / "custom"
    monkeypatch.setenv("LITELLM_UI_PATH", str(custom))

    assert ui_static._select_ui_path() == str(custom)
    assert (custom / "index.html").read_text() == "packaged"


def test_a_custom_path_that_cannot_be_created_falls_back_to_the_packaged_ui(
    packaged_ui: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker: Final = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("LITELLM_UI_PATH", str(blocker / "ui"))

    assert ui_static._select_ui_path() == str(packaged_ui)


@pytest.mark.parametrize(
    "files, expected",
    [
        pytest.param([".litellm_ui_ready"], True, id="ready marker"),
        pytest.param(["index.html", "login/index.html"], True, id="route directory"),
        pytest.param(["index.html", "login.html"], False, id="flat export"),
        pytest.param(["index.html", "_next/index.html"], False, id="only build output"),
        pytest.param(["login/index.html"], False, id="no root index"),
    ],
)
def test_an_export_counts_as_restructured_only_with_its_routes_in_place(
    tmp_path: Path, files: list[str], expected: bool
) -> None:
    for name in files:
        path: Final = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("")

    assert ui_static._is_pre_restructured(str(tmp_path)) is expected


def test_a_checkout_without_a_dashboard_build_boots_with_one_plain_error_and_no_traceback(
    packaged_ui: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    (packaged_ui / "_next").rmdir()
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    app: Final = FastAPI()
    app.get("/health")(lambda: "ok")

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        ui_static.mount_admin_ui(app)

    assert [(record.levelno, record.exc_info) for record in caplog.records] == [(logging.ERROR, None)]
    assert str(packaged_ui) in caplog.text
    client: Final = TestClient(app)
    assert client.get("/health").json() == "ok"
    assert client.get("/ui/").status_code == 404


def test_a_dashboard_build_is_served_at_the_ui_path(packaged_ui: Path) -> None:
    app: Final = FastAPI()
    ui_static.mount_admin_ui(app)

    assert TestClient(app).get("/ui/").text == "packaged"
