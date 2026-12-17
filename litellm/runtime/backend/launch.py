import os
import sys
from collections.abc import Callable, Sequence
from typing import Final

from uvicorn.main import main as uvicorn_main

from litellm.proxy.common_utils.load_config_utils import export_last_good_bucket_config_store

BACKEND_APP: Final = "litellm.runtime.backend.main:app"


def _serve(argv: Sequence[str]) -> None:
    uvicorn_main(tuple(argv), prog_name="uvicorn")


def main(argv: Sequence[str], serve: Callable[[Sequence[str]], None] = _serve) -> None:
    export_last_good_bucket_config_store(os.environ)
    serve((BACKEND_APP, *argv))


if __name__ == "__main__":
    main(sys.argv[1:])
