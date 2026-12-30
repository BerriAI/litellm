from __future__ import annotations

import os
from collections.abc import Callable
from typing import Final, cast  # noqa: TID251  # validates a dynamically loaded native callable

from litellm._logging import verbose_logger
from litellm.constants import LENS_TAG_PREFIX
from litellm.rust_bridge.bindings import NativeBinding

NativeLensLabel = Callable[[object], "tuple[str, int] | None"]


def _as_label_function(value: object) -> NativeLensLabel | None:
    return (
        cast("NativeLensLabel", value) if callable(value) else None
    )  # cast-ok: PyO3 function validated at the native boundary


LENS_LABEL: Final = NativeBinding("lens_label", validate=_as_label_function)


def lens_label(request: object) -> tuple[str, int] | None:
    native: Final = LENS_LABEL.load()
    return None if native is None else native(request)


def lens_tags(messages: object) -> tuple[str, ...]:
    if not messages or os.getenv("LITELLM_LENS_LABELS", "").strip().lower() == "false":
        return ()
    try:
        label: Final = lens_label({"messages": messages})
    except Exception as exc:
        verbose_logger.debug("lens labeling skipped: %s", exc)
        return ()
    if label is None:
        return ()
    task, difficulty = label
    return (f"{LENS_TAG_PREFIX}task:{task}", f"{LENS_TAG_PREFIX}difficulty:{difficulty}")
