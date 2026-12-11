"""Build standalone core or gateway distributions from shared repository sources."""

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT: Final = Path(__file__).resolve().parents[2]
SOURCES: Final = (
    "litellm",
    "litellm/rust",
    "model_prices_and_context_window.json",
    "README.md",
    "LICENSE",
)
PROXY_SOURCES: Final = (
    "litellm/proxy/auth/public_key.pem",
    "litellm/litellm_core_utils/tokenizers/anthropic_tokenizer.json",
)

IN_TREE_RUST_PATH: Final = "../../rust/"
PROVIDERS_DIRECTORY: Final = "litellm/llms"
SHARED_PROVIDER_PACKAGES: Final = frozenset({"base_llm", "custom_httpx", "deprecated_providers", "pass_through"})
ALL_PROVIDERS_EXTRA: Final = "all"


class BuildOptions(argparse.Namespace):
    package: str
    out_dir: Path
    sdist_only: bool


def provider_requirements(source: Path) -> dict[str, tuple[str, ...]]:
    """The requirement names each provider needs beyond the core ones, read from the runtime's own table."""
    spec: Final = importlib.util.spec_from_file_location(
        "_provider_install", source / "litellm" / "_provider_install.py"
    )
    if spec is None or spec.loader is None:
        raise SystemExit("litellm/_provider_install.py cannot be loaded")
    module: Final = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.PROVIDER_REQUIREMENTS)


def provider_extras(source: Path) -> dict[str, list[str]]:
    """One extra per provider holding the requirements the root manifest pins for it, and `all` holding every one."""
    requirements: Final = provider_requirements(source)
    pinned: Final[dict[str, list[str]]] = {}
    for value in tomllib.loads((source / "pyproject.toml").read_text())["project"]["dependencies"]:
        pinned.setdefault(re.split(r"[\s<>=!~;\[]", value, maxsplit=1)[0], []).append(value)
    unpinned: Final = {name for names in requirements.values() for name in names} - pinned.keys()
    if unpinned:
        raise SystemExit(f"pyproject.toml does not pin the provider requirements {sorted(unpinned)}")
    providers: Final = {
        path.name
        for path in (source / PROVIDERS_DIRECTORY).iterdir()
        if path.is_dir()
        and path.name.isidentifier()
        and not path.name.startswith("_")
        and path.name not in SHARED_PROVIDER_PACKAGES
    } | requirements.keys()
    extras: Final = {
        provider: [value for name in requirements.get(provider, ()) for value in pinned[name]]
        for provider in sorted(providers)
    }
    return {
        **extras,
        ALL_PROVIDERS_EXTRA: sorted({value for values in extras.values() for value in values}),
    }


def with_provider_extras(metadata: str, extras: dict[str, list[str]]) -> str:
    table: Final = "".join(f"{json.dumps(name)} = {json.dumps(values)}\n" for name, values in extras.items())
    marker: Final = "\n[project.urls]"
    if marker not in metadata:
        raise SystemExit("packaging/litellm-core/pyproject.toml no longer has a [project.urls] table to anchor extras")
    return metadata.replace(marker, f"\n[project.optional-dependencies]\n{table}{marker}", 1)


def stage_core_distribution(source: Path, destination: Path, *, package: str = "litellm-core") -> None:
    version: Final = subprocess.run(
        ["uv", "version", "--short"], cwd=source, check=True, capture_output=True, text=True
    ).stdout.strip()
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
                *SOURCES,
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
    for name, path in ((name, source / name) for name in SOURCES if package == "litellm-core" or name != "litellm"):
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
    metadata: Final = template.replace(IN_TREE_RUST_PATH, "litellm/rust/")
    (destination / "pyproject.toml").write_text(
        with_provider_extras(metadata, provider_extras(source)) if package == "litellm-core" else metadata
    )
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
