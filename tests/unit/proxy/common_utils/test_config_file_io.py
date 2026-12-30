import logging
import os
import stat
import sys
from pathlib import Path
from typing import Final

import pytest
import yaml

from litellm.proxy.common_utils.config_file_io import open_config_file, write_config_file

_SAVED: Final = {"general_settings": {"max_parallel_requests": 7}, "model_list": []}


def _write_original(config_file: Path) -> None:
    config_file.write_text("general_settings:\n  max_parallel_requests: 1\n")


def test_a_save_keeps_the_config_files_permission_bits(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    config_file.chmod(0o640)

    write_config_file(str(config_file), _SAVED)

    assert stat.S_IMODE(config_file.stat().st_mode) == 0o640
    assert yaml.safe_load(config_file.read_text()) == _SAVED


def test_a_save_reaches_every_hard_link_of_the_config_file(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    linked: Final = tmp_path / "linked.yaml"
    os.link(config_file, linked)

    write_config_file(str(config_file), _SAVED)

    assert yaml.safe_load(linked.read_text()) == _SAVED
    assert config_file.stat().st_ino == linked.stat().st_ino


@pytest.mark.skipif(not hasattr(os, "setxattr"), reason="this platform has no extended attribute calls")
def test_a_save_keeps_the_config_files_extended_attributes(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    try:
        os.setxattr(config_file, "user.litellm-test", b"kept")
    except OSError as error:
        pytest.skip(f"{tmp_path} does not take user extended attributes: {error}")

    write_config_file(str(config_file), _SAVED)

    assert os.getxattr(config_file, "user.litellm-test") == b"kept"
    assert yaml.safe_load(config_file.read_text()) == _SAVED


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="root and Windows ignore the directory's write permission"
)
def test_a_save_still_writes_a_config_file_whose_directory_takes_no_new_files(tmp_path: Path) -> None:
    directory: Final = tmp_path / "configs"
    directory.mkdir()
    config_file: Final = directory / "config.yaml"
    _write_original(config_file)
    directory.chmod(0o555)
    try:
        write_config_file(str(config_file), _SAVED)
    finally:
        directory.chmod(0o755)

    assert yaml.safe_load(config_file.read_text()) == _SAVED


@pytest.mark.skipif(not hasattr(os, "chown"), reason="this platform has no file owners")
def test_a_save_keeps_the_config_files_group(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    other_groups: Final = [group for group in os.getgroups() if group != config_file.stat().st_gid]
    if not other_groups:
        pytest.skip("the test user belongs to no second group to give the file")
    os.chown(config_file, -1, other_groups[0])

    write_config_file(str(config_file), _SAVED)

    assert config_file.stat().st_gid == other_groups[0]
    assert yaml.safe_load(config_file.read_text()) == _SAVED


@pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "posix_fallocate"),
    reason="needs RLIMIT_FSIZE and posix_fallocate to fail the write before it starts",
)
def test_a_save_that_must_write_in_place_and_runs_out_of_space_leaves_the_config_file_whole(tmp_path: Path) -> None:
    import errno
    import resource
    import signal

    config_file: Final = tmp_path / "config.yaml"
    original: Final = yaml.dump({"model_list": [{"model_name": f"model-{index}"} for index in range(200)]})
    config_file.write_text(original)
    os.link(config_file, tmp_path / "linked.yaml")
    bigger: Final = {"model_list": [{"model_name": f"renamed-model-{index}"} for index in range(200)]}
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    previous_handler: Final = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (len(original) // 2, hard_limit))
    try:
        with pytest.raises(OSError, match=os.strerror(errno.EFBIG)):
            write_config_file(str(config_file), bigger)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft_limit, hard_limit))
        signal.signal(signal.SIGXFSZ, previous_handler)

    assert config_file.read_text() == original


def test_a_save_that_must_write_in_place_warns_once_with_the_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    os.link(config_file, tmp_path / "linked.yaml")

    with caplog.at_level(logging.WARNING):
        write_config_file(str(config_file), _SAVED)
        write_config_file(str(config_file), {**_SAVED, "litellm_settings": {"drop_params": True}})

    warnings: Final = [record.getMessage() for record in caplog.records if str(config_file) in record.getMessage()]
    assert len(warnings) == 1
    assert "other hard links" in warnings[0]


def test_a_save_through_a_symlinked_config_file_keeps_the_link(tmp_path: Path) -> None:
    real_file: Final = tmp_path / "real.yaml"
    _write_original(real_file)
    config_file: Final = tmp_path / "config.yaml"
    config_file.symlink_to(real_file)

    write_config_file(str(config_file), _SAVED)

    assert config_file.is_symlink()
    assert yaml.safe_load(real_file.read_text()) == _SAVED


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="root and Windows ignore the file's write permission"
)
def test_a_save_never_replaces_a_config_file_the_proxy_may_not_write(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    original: Final = config_file.read_text()
    config_file.chmod(0o444)

    with pytest.raises(PermissionError):
        write_config_file(str(config_file), _SAVED)

    assert config_file.read_text() == original


def test_a_save_creates_a_missing_config_file(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"

    write_config_file(str(config_file), _SAVED)

    with open_config_file(str(config_file)) as saved:
        assert yaml.safe_load(saved) == _SAVED


def test_a_config_file_that_does_not_parse_is_reported_by_its_path(tmp_path: Path) -> None:
    from litellm.proxy.common_utils.load_config_utils import config_file_text

    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n  - model_name: [unclosed\n")

    with pytest.raises(yaml.YAMLError, match=str(config_file)):
        yaml.safe_load(config_file_text(open_config_file(str(config_file))))
