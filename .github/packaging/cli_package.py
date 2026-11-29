import argparse
import base64
import copy
import csv
import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final
from zipfile import ZipFile, ZipInfo

PACKAGE_DIR: Final = "litellm/cli"
PACKAGE_NAME: Final = "litellm_cli"
_COPY_CHUNK_SIZE: Final = 1024 * 1024

RecordRow = tuple[str, str, str]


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


def _name(name: str) -> str:
    prefix: Final = f"{PACKAGE_DIR}/"
    return f"{PACKAGE_NAME}/{name.removeprefix(prefix)}" if name.startswith(prefix) else name


def _info(original: ZipInfo) -> ZipInfo:
    mapped: Final = copy.copy(original)
    mapped.filename = _name(original.filename)
    return mapped


def _record_row(name: str, digest: bytes, size: int) -> RecordRow:
    return name, "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode(), str(size)


def _record(rows: tuple[RecordRow, ...], record: str) -> bytes:
    buffer: Final = io.StringIO(newline="")
    writer: Final = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    writer.writerow((record, "", ""))
    return buffer.getvalue().encode()


def _copy_member(source: ZipFile, destination: ZipFile, original: ZipInfo, mapped: ZipInfo) -> RecordRow:
    digest: Final = hashlib.sha256()
    with source.open(original) as reader, destination.open(mapped, "w") as writer:
        while chunk := reader.read(_COPY_CHUNK_SIZE):
            digest.update(chunk)
            writer.write(chunk)
    return _record_row(mapped.filename, digest.digest(), mapped.file_size)


def map_wheel(wheel: Path, *, source: Path | None = None) -> None:
    with NamedTemporaryFile(dir=wheel.parent, suffix=".whl", delete=False) as temporary:
        destination: Final = Path(temporary.name)
    try:
        with ZipFile(wheel) as archive:
            records: Final = tuple(info for info in archive.infolist() if info.filename.endswith(".dist-info/RECORD"))
            if len(records) != 1:
                raise ValueError("A wheel must contain exactly one RECORD")
            record: Final = records[0]
            entries: Final = tuple(
                (info, _info(info))
                for info in archive.infolist()
                if info != record and (source is None or not info.filename.startswith(f"{PACKAGE_DIR}/"))
            )
            additions: Final = () if source is None else editable_support(source)
            names: Final = (*(mapped.filename for _, mapped in entries), *(name for name, _ in additions))
            if len(names) != len(frozenset(names)):
                raise ValueError("The CLI package mapping would overwrite a wheel member")
            if source is None and not any(name.startswith(f"{PACKAGE_NAME}/") for name in names):
                raise ValueError("The wheel does not contain the CLI package")
            with ZipFile(destination, "w") as output:
                copied: Final = tuple(_copy_member(archive, output, original, mapped) for original, mapped in entries)
                for name, data in additions:
                    output.writestr(name, data)
                added: Final = tuple(
                    _record_row(name, hashlib.sha256(data).digest(), len(data)) for name, data in additions
                )
                output.writestr(record, _record((*copied, *added), record.filename))
        os.replace(destination, wheel)
    finally:
        destination.unlink(missing_ok=True)


if __name__ == "__main__":
    parser: Final = argparse.ArgumentParser()
    parser.add_argument("wheels", nargs="+", type=Path)
    for wheel in parser.parse_args().wheels:
        map_wheel(wheel)
