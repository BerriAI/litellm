"""Derive the `litellm` wheel that installs its SDK through `litellm-core[all]`.

The inputs are the full `litellm` wheel and the `litellm-core` wheel built from the same sources. The output keeps
only the files `litellm-core` does not ship, so installing it leaves the same files and requirements as the full wheel.
"""

import argparse
import base64
import hashlib
import sys
import zipfile
from pathlib import Path
from typing import Final

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

CORE_DISTRIBUTION: Final = "litellm-core"
ALL_PROVIDERS_EXTRA: Final = "all"
NATIVE_SUFFIXES: Final = (".so", ".pyd", ".dylib")
PURE_TAG: Final = "py3-none-any"


class ThinOptions(argparse.Namespace):
    litellm_wheel: Path
    core_wheel: Path
    out_dir: Path


def _dist_info(wheel: Path) -> str:
    name, version, _, _ = parse_wheel_filename(wheel.name)
    return f"{canonicalize_name(name).replace('-', '_')}-{version}.dist-info/"


def _is_base_requirement(line: str) -> bool:
    if not line.startswith("Requires-Dist:"):
        return False
    marker: Final = Requirement(line.partition(":")[2].strip()).marker
    return marker is None or "extra" not in str(marker)


def thin_metadata(metadata: str, version: str) -> str:
    """`metadata` with every requirement outside an extra replaced by the pinned `litellm-core[all]`."""
    headers, separator, body = metadata.partition("\n\n")
    lines: Final = headers.split("\n")
    kept: Final = [line for line in lines if not _is_base_requirement(line)]
    position: Final = next((index for index, line in enumerate(lines) if line.startswith("Requires-Dist:")), len(kept))
    core: Final = f"Requires-Dist: {CORE_DISTRIBUTION}[{ALL_PROVIDERS_EXTRA}]=={version}"
    return "\n".join([*kept[:position], core, *kept[position:]]) + separator + body


def _record_line(name: str, content: bytes) -> str:
    digest: Final = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(content)}"


def build_thin_wheel(litellm_wheel: Path, core_wheel: Path, out_dir: Path) -> Path:
    name, version, _, _ = parse_wheel_filename(litellm_wheel.name)
    core_name, core_version, _, _ = parse_wheel_filename(core_wheel.name)
    if canonicalize_name(core_name) != CORE_DISTRIBUTION or core_version != version:
        raise SystemExit(f"{core_wheel.name} is not the {CORE_DISTRIBUTION} wheel of {litellm_wheel.name}")
    dist_info: Final = _dist_info(litellm_wheel)
    core_dist_info: Final = _dist_info(core_wheel)
    files: Final[dict[str, bytes]] = {}
    with zipfile.ZipFile(litellm_wheel) as full, zipfile.ZipFile(core_wheel) as core:
        shipped_by_core: Final = {
            entry.filename for entry in core.infolist() if not entry.filename.startswith(core_dist_info)
        }
        for entry in full.infolist():
            if entry.is_dir() or entry.filename == f"{dist_info}RECORD":
                continue
            content = full.read(entry)
            if entry.filename not in shipped_by_core:
                files[entry.filename] = content
            elif not entry.filename.endswith(NATIVE_SUFFIXES) and core.read(entry.filename) != content:
                raise SystemExit(f"{entry.filename} differs between the wheels, so they were not built from one tree")
    native: Final = any(name.endswith(NATIVE_SUFFIXES) for name in files)
    files[f"{dist_info}METADATA"] = thin_metadata(files[f"{dist_info}METADATA"].decode(), str(version)).encode()
    if not native:
        files[f"{dist_info}WHEEL"] = "".join(
            f"{line}\n"
            for line in [
                *(
                    line
                    for line in files[f"{dist_info}WHEEL"].decode().splitlines()
                    if not line.startswith(("Tag:", "Root-Is-Purelib:"))
                ),
                "Root-Is-Purelib: true",
                f"Tag: {PURE_TAG}",
            ]
        ).encode()
    record: Final = "".join(f"{_record_line(name, content)}\n" for name, content in files.items())
    out_dir.mkdir(parents=True, exist_ok=True)
    target: Final = out_dir / (
        litellm_wheel.name if native else f"{canonicalize_name(name).replace('-', '_')}-{version}-{PURE_TAG}.whl"
    )
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as thin:
        for name, content in files.items():
            thin.writestr(name, content)
        thin.writestr(f"{dist_info}RECORD", f"{record}{dist_info}RECORD,,\n")
    return target


def main() -> None:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litellm-wheel", type=Path, required=True)
    parser.add_argument("--core-wheel", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args: Final = parser.parse_args(namespace=ThinOptions())
    sys.stdout.write(f"{build_thin_wheel(args.litellm_wheel, args.core_wheel, args.out_dir)}\n")


if __name__ == "__main__":
    main()
