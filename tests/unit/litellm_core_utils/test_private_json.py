import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.private_json import (
    overwrite_private_json,
    tighten_private_file,
    write_private_bytes,
    write_private_json,
    write_private_text,
)


class TestOverwritePrivateJson:
    def test_replaces_the_contents_of_the_file_already_there(self, tmp_path):
        path = tmp_path / "token.json"
        write_private_json(str(path), {"key": "sk-" + "a" * 700})

        overwrite_private_json(str(path), {"user_id": "u-1"})

        assert json.loads(path.read_text()) == {"user_id": "u-1"}

    def test_refuses_to_create_the_file_it_was_asked_to_rewrite(self, tmp_path):
        """This is the one writer that does not go through a private temp file, so a path it creates
        would land with whatever the umask allows. Refusing keeps it unable to put a world-readable
        file where the caller believed a private one already was."""
        path = tmp_path / "token.json"

        with pytest.raises(FileNotFoundError):
            overwrite_private_json(str(path), {"user_id": "u-1"})

        assert not path.exists()

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
    def test_keeps_the_owner_only_mode_the_file_was_created_with(self, tmp_path):
        path = tmp_path / "token.json"
        write_private_json(str(path), {"key": "sk-live"})

        overwrite_private_json(str(path), {"user_id": "u-1"})

        assert stat.S_IMODE(path.stat().st_mode) == 0o600


class TestWritePrivateBytes:
    def test_replaces_the_file_in_one_step_so_a_reader_holding_the_old_one_keeps_it_whole(self, tmp_path):
        path = tmp_path / "script.py"
        write_private_bytes(str(path), b"print('one')\n" * 200)
        before = path.stat().st_ino

        with path.open("rb") as reader:
            write_private_bytes(str(path), b"print('two')\n")
            assert reader.read() == b"print('one')\n" * 200

        assert path.read_bytes() == b"print('two')\n"
        assert path.stat().st_ino != before
        assert [child.name for child in tmp_path.iterdir()] == ["script.py"]

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
    def test_lands_owner_only_and_a_refused_stage_leaves_the_previous_file_untouched(self, tmp_path):
        path = tmp_path / "script.py"
        write_private_bytes(str(path), b"first")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

        tmp_path.chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                write_private_bytes(str(path), b"second")
        finally:
            tmp_path.chmod(0o700)
        assert path.read_bytes() == b"first"


@pytest.fixture
def permissive_umask() -> Iterator[None]:
    previous: Final = os.umask(0)
    yield
    os.umask(previous)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
class TestWritePrivateText:
    def test_creates_the_file_owner_only_even_under_a_permissive_umask(
        self, tmp_path: Path, permissive_umask: None
    ) -> None:
        path: Final = tmp_path / "token"

        write_private_text(str(path), "test-token-new")

        assert path.read_text() == "test-token-new"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert [child.name for child in tmp_path.iterdir()] == ["token"]

    def test_replaces_existing_file_with_new_owner_only_inode_so_open_readers_keep_old_text(
        self, tmp_path: Path, permissive_umask: None
    ) -> None:
        path: Final = tmp_path / "token"
        path.write_text("test-token-old-and-much-longer-than-the-new-one")
        path.chmod(0o644)
        inode_before: Final = path.stat().st_ino

        with path.open("r", encoding="utf-8") as prior_reader:
            write_private_text(str(path), "test-token-new")
            assert prior_reader.read() == "test-token-old-and-much-longer-than-the-new-one"

        assert path.read_text() == "test-token-new"
        assert path.stat().st_ino != inode_before
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert [child.name for child in tmp_path.iterdir()] == ["token"]

    def test_replaces_symlink_entry_with_owner_only_file_and_leaves_target_untouched(
        self, tmp_path: Path, permissive_umask: None
    ) -> None:
        target: Final = tmp_path / "mounted-token"
        target.write_text("test-token-old")
        target.chmod(0o644)
        link: Final = tmp_path / "token"
        link.symlink_to(target)

        write_private_text(str(link), "test-token-new")

        assert not link.is_symlink()
        assert link.read_text() == "test-token-new"
        assert stat.S_IMODE(link.stat().st_mode) == 0o600
        assert target.read_text() == "test-token-old"
        assert stat.S_IMODE(target.stat().st_mode) == 0o644

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
    def test_refuses_write_when_parent_directory_is_not_writable_and_keeps_old_file(self, tmp_path: Path) -> None:
        path: Final = tmp_path / "token"
        path.write_text("test-token-old")
        path.chmod(0o644)
        inode_before: Final = path.stat().st_ino

        tmp_path.chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                write_private_text(str(path), "test-token-new")
        finally:
            tmp_path.chmod(0o700)

        assert path.read_text() == "test-token-old"
        assert path.stat().st_ino == inode_before
        assert stat.S_IMODE(path.stat().st_mode) == 0o644

    def test_cleans_up_staged_file_and_keeps_old_file_when_replace_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path: Final = tmp_path / "token"
        path.write_text("test-token-old")
        path.chmod(0o644)
        inode_before: Final = path.stat().st_ino

        def _refuse_replace(src: object, dst: object) -> None:
            raise PermissionError("cannot replace")

        monkeypatch.setattr(os, "replace", _refuse_replace)

        with pytest.raises(PermissionError):
            write_private_text(str(path), "test-token-new")

        assert path.read_text() == "test-token-old"
        assert path.stat().st_ino == inode_before
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
        assert [child.name for child in tmp_path.iterdir()] == ["token"]


def _refuse_mode_change(target: object, mode: int, **kwargs: object) -> None:
    raise PermissionError("not the owner")


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
class TestTightenPrivateFile:
    @pytest.fixture
    def warnings(self, caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
        verbose_logger.addHandler(caplog.handler)
        yield caplog
        verbose_logger.removeHandler(caplog.handler)

    @pytest.mark.parametrize(
        ("before", "after"),
        ((0o644, 0o600), (0o660, 0o600), (0o755, 0o700), (0o440, 0o400), (0o400, 0o400), (0o600, 0o600)),
    )
    def test_drops_group_and_world_access_and_keeps_the_owners_bits(
        self, tmp_path: Path, before: int, after: int
    ) -> None:
        path: Final = tmp_path / "token"
        path.write_text("test-token-saved")
        path.chmod(before)

        tighten_private_file(str(path))

        assert stat.S_IMODE(path.stat().st_mode) == after
        assert path.read_text() == "test-token-saved"

    def test_warns_and_leaves_the_file_readable_when_os_refuses_chmod(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warnings: pytest.LogCaptureFixture
    ) -> None:
        path: Final = tmp_path / "token"
        path.write_text("test-token-old")
        path.chmod(0o644)
        monkeypatch.setattr(os, "chmod", _refuse_mode_change)

        tighten_private_file(str(path))

        assert path.read_text() == "test-token-old"
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
        assert f"{path} is readable by other accounts" in warnings.text


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
@pytest.mark.parametrize(
    ("os_name", "setting", "before", "operation", "after"),
    [
        pytest.param("posix", "true", None, "write", 0o644, id="new file keeps the umask mode"),
        pytest.param("posix", "true", 0o640, "write", 0o640, id="rewrite keeps the mode"),
        pytest.param("posix", "TRUE", 0o644, "read", 0o644, id="read keeps the mode"),
        pytest.param("posix", "true", 0o440, "read", 0o440, id="read keeps a read-only mode"),
        pytest.param("posix", "false", 0o644, "read", 0o600, id="false keeps owner-only modes"),
        pytest.param("posix", "1", None, "write", 0o600, id="other values keep owner-only modes"),
        pytest.param("nt", "", 0o644, "read", 0o644, id="non-POSIX read keeps the mode"),
        pytest.param("nt", "", 0o640, "write", 0o640, id="non-POSIX rewrite keeps the mode"),
    ],
)
def test_token_files_keep_mode_setting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    os_name: str,
    setting: str,
    before: int | None,
    operation: str,
    after: int,
) -> None:
    monkeypatch.setenv("LITELLM_TOKEN_FILES_KEEP_MODE", setting)
    path: Final = tmp_path / "token"
    if before is not None:
        path.write_text("test-token-saved")
        path.chmod(before)
    previous_umask: Final = os.umask(0o022)
    try:
        with monkeypatch.context() as host:
            host.setattr(os, "name", os_name)
            if operation == "write":
                write_private_text(str(path), "test-token-new")
            else:
                tighten_private_file(str(path))
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(path.stat().st_mode) == after
    assert path.read_text() == ("test-token-new" if operation == "write" else "test-token-saved")
