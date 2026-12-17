"""Backend launcher for a bucket config: export the last good config store, then run uvicorn.

LiteLLM imports wait for ``main``: every uvicorn worker imports this module again
before it can answer its first 5 s health ping, so a slow host would kill each one.

Run with:
    python -m backend.launch --workers 4 --host 0.0.0.0 --port 4001
"""

import os
import sys
from collections.abc import Callable, Sequence
from typing import Final

from uvicorn.main import main as uvicorn_main

BACKEND_APP: Final = "litellm.runtime.backend.main:app"


def _serve(argv: Sequence[str]) -> None:
    uvicorn_main(tuple(argv), prog_name="uvicorn")


def main(argv: Sequence[str], serve: Callable[[Sequence[str]], None] = _serve) -> None:
    from litellm.proxy.common_utils.load_config_utils import export_last_good_bucket_config_store

    export_last_good_bucket_config_store(os.environ)
    serve((BACKEND_APP, *argv))


if __name__ == "__main__":
    main(sys.argv[1:])
