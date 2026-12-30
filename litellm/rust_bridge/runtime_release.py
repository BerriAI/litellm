from litellm._version import MetadataRelease, Release, WheelRelease


def _install(sdk: Release, *flags: str) -> str:
    return " ".join(("python -m pip install", *flags, f"litellm-runtime==={sdk.version}"))


def refusal(sdk: Release | None, runtime: Release | None) -> ImportError | None:
    match sdk, runtime:
        case None, None:
            return ImportError("Missing LiteLLM runtime. Run 'uv sync --frozen'.")
        case None, _:
            return None
        case _, None:
            return ImportError(f"Missing LiteLLM runtime. Run '{_install(sdk)}'.")
        case WheelRelease(), MetadataRelease():
            return ImportError(f"litellm-runtime has no embedded version. Run '{_install(sdk, '--force-reinstall')}'.")
        case _ if sdk.version != runtime.version:
            return ImportError(f"Incompatible litellm-runtime {runtime.version}. Run '{_install(sdk)}'.")
        case _:
            return None
