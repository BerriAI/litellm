import argparse
import base64
import copy
import csv
import hashlib
import io
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final
from zipfile import ZipFile, ZipInfo

PACKAGE_DIR: Final = "litellm/cli"
PACKAGE_NAME: Final = "litellm_cli"
SOURCE_ALIAS: Final = f".data/platlib/{PACKAGE_NAME}/__init__.py"
INSTALLED_FOLDERS: Final = (
    (f"{PACKAGE_DIR}/", f"{PACKAGE_NAME}/"),
    ("litellm/proxy/_experimental/out/", "litellm/proxy/_ui/"),
)


def editable_support(source: Path) -> tuple[tuple[str, bytes], ...]:
    module: Final = "_litellm_cli_editable"
    finder: Final = (
        "import importlib.util\nimport sys\n\n"
        "class _Finder:\n"
        "    @staticmethod\n"
        "    def find_spec(fullname, path=None, target=None):\n"
        f"        if fullname == {PACKAGE_NAME!r}:\n"
        "            return importlib.util.spec_from_file_location(\n"
        f"                fullname, {str(source / '__init__.py')!r},\n"
        f"                submodule_search_locations=[{str(source)!r}])\n"
        "        return None\n\n"
        "sys.meta_path.insert(0, _Finder())\n"
    )
    return ((f"{module}.py", finder.encode()), (f"{module}.pth", f"import {module}\n".encode()))


def release_module(wheel: Path) -> tuple[tuple[str, bytes], ...]:
    version: Final = wheel.name.split("-")[1]
    return (("litellm/_release.py", f"version = {version!r}\n".encode()),)


def _name(name: str) -> str:
    return next(
        (installed + name.removeprefix(source) for source, installed in INSTALLED_FOLDERS if name.startswith(source)),
        name,
    )


def _info(original: ZipInfo) -> ZipInfo:
    mapped: Final = copy.copy(original)
    mapped.filename = _name(original.filename)
    return mapped


def _new_member(name: str) -> ZipInfo:
    member: Final = ZipInfo(name)
    # The Unix mode lives in the high 16 bits. zipfile's 0600 default stops other users importing after a root unzip
    member.external_attr = (stat.S_IFREG | 0o644) << 16
    return member


def _record(entries: tuple[tuple[ZipInfo, bytes], ...], record: str) -> bytes:
    buffer: Final = io.StringIO(newline="")
    writer: Final = csv.writer(buffer, lineterminator="\n")
    writer.writerows(
        (
            info.filename,
            "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(),
            str(len(data)),
        )
        for info, data in entries
    )
    writer.writerow((record, "", ""))
    return buffer.getvalue().encode()


def map_wheel(wheel: Path, *, source: Path | None = None) -> None:
    additions: Final = release_module(wheel) if source is None else editable_support(source)
    replaced: Final = frozenset(name for name, _ in additions)
    with ZipFile(wheel) as archive:
        records: Final = tuple(info for info in archive.infolist() if info.filename.endswith(".dist-info/RECORD"))
        if len(records) != 1:
            raise ValueError("A wheel must contain exactly one RECORD")
        entries: Final = tuple(
            (_info(info), archive.read(info))
            for info in archive.infolist()
            if not info.is_dir()
            and info != records[0]
            and info.filename not in replaced
            and not info.filename.endswith(SOURCE_ALIAS)
            and (source is None or not info.filename.startswith(f"{PACKAGE_DIR}/"))
        )
    contents: Final = (*entries, *((_new_member(name), data) for name, data in additions))
    names: Final = tuple(info.filename for info, _ in contents)
    if len(names) != len(frozenset(names)):
        raise ValueError("The CLI package mapping would overwrite a wheel member")
    if source is None and not any(name.startswith(f"{PACKAGE_NAME}/") for name in names):
        raise ValueError("The wheel does not contain the CLI package")
    with NamedTemporaryFile(dir=wheel.parent, suffix=".whl", delete=False) as temporary:
        destination: Final = Path(temporary.name)
    try:
        with ZipFile(destination, "w") as archive:
            for info, data in contents:
                archive.writestr(info, data)
            archive.writestr(records[0], _record(contents, records[0].filename))
        os.replace(destination, wheel)
    finally:
        destination.unlink(missing_ok=True)


if __name__ == "__main__":
    parser: Final = argparse.ArgumentParser()
    parser.add_argument("wheels", nargs="+", type=Path)
    for wheel in parser.parse_args().wheels:
        map_wheel(wheel)
