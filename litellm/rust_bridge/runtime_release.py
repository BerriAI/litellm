from types import ModuleType
from typing import Final

from litellm._version import UNKNOWN


def checked_runtime(sdk: str, runtime: ModuleType | None) -> ModuleType | ImportError:
    repair: Final = (
        "uv sync --frozen" if sdk == UNKNOWN else f"python -m pip install --force-reinstall litellm-runtime==={sdk}"
    )
    match runtime:
        case None:
            return ImportError(f"Missing LiteLLM runtime. Run '{repair}'.")
        case ModuleType(__version__=str(version)) if version:
            if sdk in (UNKNOWN, version):
                return runtime
            return ImportError(f"Incompatible litellm-runtime {version}. Run '{repair}'.")
        case _:
            return ImportError(f"litellm-runtime has no embedded version. Run '{repair}'.")
