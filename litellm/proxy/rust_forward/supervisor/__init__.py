import asyncio
import os
import sys
import sysconfig
from collections.abc import Callable, Sequence
from typing import Final

from typing_extensions import assert_never

from litellm.proxy.rust_forward.platform import Platform, current_platform
from litellm.proxy.rust_forward.server import PythonServer
from litellm.proxy.rust_forward.supervisor.lifecycle import FAILURE
from litellm.proxy.rust_forward.supervisor.preflight import StartupError, gateway_binary, startup_check
from litellm.proxy.rust_forward.supervisor.prometheus import supervised_multiproc_dir
from litellm.proxy.rust_forward.supervisor.runtime import SpawnFailed, exit_like, run

OWN_COMMAND: Final = (sys.executable, *sys.orig_argv[1:])
SERVING_WITHOUT_RUST: Final = "so Python serves the public port without Rust forwarding"


def _nothing_to_prepare() -> None:
    pass


def supervise(
    server: PythonServer,
    command: Sequence[str] = OWN_COMMAND,
    before_start: Callable[[], None] = _nothing_to_prepare,
    scripts_dir: str = sysconfig.get_path("scripts"),
    platform: Platform | None = None,
) -> int | StartupError:
    """Serve ``server``'s public port from Rust and run ``command`` behind it, or say why that cannot start.

    A refusal is returned for the caller to serve from Python alone, and ``before_start`` runs only once forwarding
    is known to be possible, so a refused start leaves nothing behind. The prometheus multiprocess directory both
    children write is prepared at the same point, so each inherits it.
    """
    chosen: Final = current_platform() if platform is None else platform
    checked: Final = startup_check(chosen, server, gateway_binary(chosen, scripts_dir))
    if isinstance(checked, StartupError):
        sys.stderr.write(f"{checked.reason}, {SERVING_WITHOUT_RUST}\n")
        return checked
    before_start()
    try:
        with supervised_multiproc_dir(server.config_path, os.environ) as prometheus_multiproc_dir:
            outcome: Final = asyncio.run(run(chosen, checked, command, server, prometheus_multiproc_dir))
    except OSError as error:
        return _startup_failed(error)
    match outcome:
        case SpawnFailed(error):
            return _startup_failed(error)
        case int():
            return exit_like(outcome, chosen.stop_signals)
        case _:
            assert_never(outcome)


def _startup_failed(error: OSError) -> int:
    sys.stderr.write(f"Rust gateway startup failed: {error}\n")
    return FAILURE
