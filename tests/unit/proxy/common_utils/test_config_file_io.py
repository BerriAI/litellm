import os
import stat
import sys
from pathlib import Path
from typing import Final

import pytest
import yaml

from litellm.proxy.common_utils.config_file_io import blank_padding, open_config_file, write_config_file
from litellm.proxy.common_utils.load_config_utils import config_file_text

_SAVED: Final = {"general_settings": {"max_parallel_requests": 7}, "model_list": []}


def _write_original(config_file: Path) -> None:
    config_file.write_text("general_settings:\n  max_parallel_requests: 1\n")


def test_a_save_rewrites_config_yaml_itself_so_every_name_for_the_file_sees_it(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    _write_original(config_file)
    config_file.chmod(0o640)
    linked: Final = tmp_path / "mounted-elsewhere.yaml"
    os.link(config_file, linked)
    inode: Final = config_file.stat().st_ino

    write_config_file(str(config_file), _SAVED)

    assert config_file.stat().st_ino == inode
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o640
    assert yaml.safe_load(linked.read_text()) == _SAVED
    assert sorted(tmp_path.iterdir()) == sorted([config_file, linked])


def test_a_save_shorter_than_the_old_file_leaves_none_of_the_old_text(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text(yaml.dump({"model_list": [{"model_name": f"model-{index}"} for index in range(50)]}))

    write_config_file(str(config_file), _SAVED)

    assert yaml.safe_load(config_file.read_text()) == _SAVED


@pytest.mark.parametrize("old_bytes_past_the_new_end", [0, 1, 2, 500])
def test_a_save_stopped_before_it_cuts_the_old_tail_leaves_the_new_config_on_disk(
    old_bytes_past_the_new_end: int,
) -> None:
    data: Final = yaml.dump(_SAVED, default_flow_style=False).encode()

    on_disk_before_the_cut: Final = data + blank_padding(old_bytes_past_the_new_end)

    assert len(on_disk_before_the_cut) == len(data) + old_bytes_past_the_new_end
    assert yaml.safe_load(on_disk_before_the_cut) == _SAVED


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
def test_a_save_never_writes_a_config_file_the_proxy_may_not_write(tmp_path: Path) -> None:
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

    assert yaml.safe_load(config_file_text(open_config_file(str(config_file)))) == _SAVED


def test_a_config_file_that_does_not_parse_is_reported_by_its_path(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_text("model_list:\n  - model_name: [unclosed\n")

    with pytest.raises(yaml.YAMLError, match=str(config_file)):
        yaml.safe_load(config_file_text(open_config_file(str(config_file))))
