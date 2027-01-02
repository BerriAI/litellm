"""Stage the sources of a standalone core or gateway distribution from the shared repository."""

import re
import shutil
import subprocess
from pathlib import Path
from types import MappingProxyType
from typing import Final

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
CHECKOUT_BACKEND: Final = 'build-backend = "build_backend"\nbackend-path = ["."]'
ARCHIVE_BACKENDS: Final = MappingProxyType(
    {"litellm-core": 'build-backend = "uv_build"', "litellm-proxy": 'build-backend = "maturin"'}
)


def stage_standalone_distribution(source: Path, destination: Path, *, package: str = "litellm-core") -> None:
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
    checkout_manifest: Final = (source / "litellm" / "packaging" / package / "pyproject.toml").read_text()
    if CHECKOUT_BACKEND not in checkout_manifest:
        raise SystemExit(
            f"packaging/{package}/pyproject.toml must keep " + CHECKOUT_BACKEND.replace("\n", " directly above ")
        )
    template: Final = checkout_manifest.replace(CHECKOUT_BACKEND, ARCHIVE_BACKENDS[package])
    if package == "litellm-proxy" and IN_TREE_RUST_PATH not in template:
        raise SystemExit(f"packaging/{package}/pyproject.toml no longer points at {IN_TREE_RUST_PATH}")
    metadata: Final = (
        re.sub(r'"litellm-runtime==[^"]+"', f'"litellm-runtime=={version}"', template)
        if package == "litellm-core"
        else template.replace(IN_TREE_RUST_PATH, "litellm/rust/")
    )
    (destination / "pyproject.toml").write_text(metadata)
    if package == "litellm-core":
        (destination / "litellm/_release.py").write_text(f"version = {version!r}\n")
    for name in PROXY_SOURCES if package == "litellm-proxy" else ():
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination / name)
    subprocess.run(["uv", "version", version, "--frozen"], cwd=destination, check=True)
