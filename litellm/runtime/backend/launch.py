"""Backend launcher for a bucket config: export the last good config store, then run uvicorn.

It never imports LiteLLM, so the uvicorn supervisor stays small and every uvicorn worker, which
imports this module again, can answer its first 5 s health ping on a slow host. The store it
exports must match what ``litellm.proxy.common_utils.load_config_utils`` reads in the workers.

Run with:
    python -m backend.launch --workers 4 --host 0.0.0.0 --port 4001
"""

import atexit
import base64
import logging
import os
import shutil
import ssl
import sys
import tempfile
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from typing import Final

from uvicorn.main import main as uvicorn_main

BACKEND_APP: Final = "litellm.runtime.backend.main:app"
LAST_GOOD_CONFIG_DIR_ENV: Final = "LITELLM_CONFIG_BUCKET_LAST_GOOD_DIR"
LAST_GOOD_CONFIG_KEY_ENV: Final = "LITELLM_CONFIG_BUCKET_LAST_GOOD_KEY"

_logger: Final = logging.getLogger(__name__)


def _remove_directory_created_by(creator_pid: int, directory: str) -> None:
    if os.getpid() == creator_pid:
        shutil.rmtree(directory, ignore_errors=True)


def export_last_good_bucket_config_store(
    environ: MutableMapping[str, str],  # mutable-ok: the store is exported to every worker started after this
) -> None:
    if environ.get("LITELLM_CONFIG_BUCKET_NAME") is None:
        return
    try:
        directory: Final = tempfile.mkdtemp(prefix="litellm_bucket_config_")
    except OSError as e:
        _logger.warning(
            "Could not create a directory for the last good bucket config, so a worker restarted while the bucket "
            "is unreadable will fail to start: %s",
            e,
        )
        return
    atexit.register(_remove_directory_created_by, os.getpid(), directory)
    environ[LAST_GOOD_CONFIG_DIR_ENV] = directory  # rebind-ok: exported to every worker started after this
    environ[LAST_GOOD_CONFIG_KEY_ENV] = base64.urlsafe_b64encode(ssl.RAND_bytes(32)).decode()  # rebind-ok: same


def _uvicorn_workers(params: Mapping[str, object]) -> int:
    workers: Final = params.get("workers")
    if isinstance(workers, int):
        return workers
    web_concurrency: Final = os.environ.get("WEB_CONCURRENCY", "")
    return int(web_concurrency) if web_concurrency.isdigit() else 1


def serves_in_one_process(uvicorn_args: Sequence[str]) -> bool:
    params: Final[Mapping[str, object]] = uvicorn_main.make_context(
        "uvicorn", list(uvicorn_args), resilient_parsing=True
    ).params
    return params.get("reload") is not True and _uvicorn_workers(params) <= 1


def _serve(argv: Sequence[str]) -> None:
    uvicorn_main(tuple(argv), prog_name="uvicorn")


def main(argv: Sequence[str], serve: Callable[[Sequence[str]], None] = _serve) -> None:
    uvicorn_args: Final = (BACKEND_APP, *argv)
    if not serves_in_one_process(uvicorn_args):
        export_last_good_bucket_config_store(os.environ)
    serve(uvicorn_args)


if __name__ == "__main__":
    main(sys.argv[1:])
