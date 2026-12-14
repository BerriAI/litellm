"""Build standalone core or gateway distributions from shared repository sources.

Do not rename or move this file, and keep `--package`, `--sdist-only`, and `--out-dir`. The release
workflow finds it at this exact path and runs it with those flags. Under any other name a release
builds no `litellm-core` and no `litellm-proxy` and still publishes `litellm`.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
SOURCES: Final = (
    "litellm",
    "README.md",
    "LICENSE",
)
NATIVE_SOURCES: Final = ("litellm/rust", "model_prices_and_context_window.json", "LICENSE")
PROXY_SOURCES: Final = (
    "litellm/proxy/auth/public_key.pem",
    "litellm/litellm_core_utils/tokenizers/anthropic_tokenizer.json",
)

IN_TREE_RUST_PATH: Final = "../../rust/"


class BuildOptions(argparse.Namespace):
    package: str
    out_dir: Path
    sdist_only: bool


def stage_core_distribution(source: Path, destination: Path, *, package: str = "litellm-core") -> None:
    version: Final = subprocess.run(
        ["uv", "version", "--short"], cwd=source, check=True, capture_output=True, text=True
    ).stdout.strip()
    sources: Final = SOURCES if package == "litellm-core" else NATIVE_SOURCES
    ignored: Final = frozenset(
        source / name
        for name in subprocess.run(
            [
                "git",
                "ls-files",
                "--ignored",
                "--cached",
                "--others",
                "--exclude-standard",
                "--directory",
                "-z",
                "--",
                *sources,
            ],
            cwd=source,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split("\0")
        if name
    )

    def ignored_sources(directory: str, names: list[str]) -> set[str]:
        workspace_sources: Final = (
            {
                "enterprise",
                "proxy-extras",
                "packaging",
                "rust",
                "cli",
                "scripts",
                "runtime",
                "schema.prisma",
                "ui",
                "vscode-extension",
                "deploy",
            }
            if Path(directory) == source / "litellm"
            else set()
        )
        return (
            workspace_sources
            | {name for name in names if Path(directory) / name in ignored}
            | shutil.ignore_patterns("__pycache__", ".pytest_cache", ".ruff_cache", "target", ".git", "*.so", "*.pyd")(
                directory, names
            )
        )

    destination.mkdir(parents=True, exist_ok=True)
    for name in sources:
        path: Final = source / name
        if path.is_dir():
            shutil.copytree(
                path,
                destination / name,
                ignore=ignored_sources,
            )
        else:
            shutil.copy2(path, destination / name)
    template: Final = (source / "litellm" / "packaging" / package / "pyproject.toml").read_text()
    if package == "litellm-proxy" and IN_TREE_RUST_PATH not in template:
        raise SystemExit(f"packaging/{package}/pyproject.toml no longer points at {IN_TREE_RUST_PATH}")
    metadata: Final = (
        re.sub(r'"litellm-runtime==[^"]+"', f'"litellm-runtime=={version}"', template)
        if package == "litellm-core"
        else template.replace(IN_TREE_RUST_PATH, "litellm/rust/")
    )
    (destination / "pyproject.toml").write_text(metadata)
    for name in PROXY_SOURCES if package == "litellm-proxy" else ():
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination / name)
    subprocess.run(["uv", "version", version, "--frozen"], cwd=destination, check=True)


def build_core_distribution(output: Path, *, sdist_only: bool = False, package: str = "litellm-core") -> None:
    output_path: Final = output.resolve()
    with tempfile.TemporaryDirectory(prefix="litellm-core-") as temporary:
        stage: Final = Path(temporary)
        stage_core_distribution(ROOT, stage, package=package)
        subprocess.run(
            ["uv", "build", "--python", sys.executable, "--out-dir", str(output_path)]
            + (["--sdist"] if sdist_only else []),
            cwd=stage,
            check=True,
        )


def main() -> None:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", choices=("litellm-core", "litellm-proxy"), default="litellm-core")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist/core")
    parser.add_argument(
        "--sdist-only", action="store_true", help="Build only the source archive, without compiling a wheel"
    )
    args: Final = parser.parse_args(namespace=BuildOptions())
    build_core_distribution(Path(args.out_dir), sdist_only=args.sdist_only, package=args.package)


if __name__ == "__main__":
    main()
