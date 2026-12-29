import asyncio
import sys
from types import FrameType
from typing import Final

from gunicorn.arbiter import Arbiter
from uvicorn.workers import UvicornWorker

from litellm.constants import DEFAULT_MAX_REQUEST_HEADER_SIZE
from litellm.proxy.pipelined_request_guard import http_protocol
from litellm.proxy.shutdown.graceful_shutdown_manager import GracefulShutdownManager
from litellm.proxy.shutdown.gunicorn_multi_worker_drain import GunicornMultiWorkerDrain
from litellm.proxy.shutdown.recycling_uvicorn_server import RecyclingUvicornServer


def build_graceful_shutdown_uvicorn_worker(
    timeout_graceful_shutdown: float,
    max_request_header_size: int | None = None,
    *,
    recycle_workers: bool = False,
    reset_pipelined_requests: bool = False,
    log_pipelined_requests: bool = False,
    multi_worker_drain: GunicornMultiWorkerDrain | None = None,
) -> type[UvicornWorker]:
    protocol: Final = http_protocol(
        recycle_workers=recycle_workers,
        reset_pipelined_requests=reset_pipelined_requests,
        log_pipelined_requests=log_pipelined_requests,
    )

    class GracefulShutdownUvicornWorker(UvicornWorker):
        def __init__(self, *args: object) -> None:
            self._drain_loop: asyncio.AbstractEventLoop | None = None
            self._drain_task: asyncio.Task[int] | None = None
            self.CONFIG_KWARGS = {
                **UvicornWorker.CONFIG_KWARGS,
                **({"http": protocol} if protocol is not None else {}),
                "timeout_graceful_shutdown": timeout_graceful_shutdown,
                "h11_max_incomplete_event_size": (
                    max_request_header_size if max_request_header_size is not None else DEFAULT_MAX_REQUEST_HEADER_SIZE
                ),
            }
            super().__init__(*args)

        def handle_usr1(self, sig: int, frame: FrameType | None) -> None:
            super().handle_usr1(sig, frame)
            if self._drain_loop is not None:
                self._drain_loop.call_soon_threadsafe(self._start_multi_worker_drain)

        def _start_multi_worker_drain(self) -> None:
            if multi_worker_drain is None or not multi_worker_drain.is_requested():
                return
            if self._drain_task is not None:
                return
            self._drain_task = asyncio.create_task(self._drain_worker())

        async def _drain_worker(self) -> int:
            if multi_worker_drain is None:
                return 0
            GracefulShutdownManager.start_shutdown()
            drained: Final = await GracefulShutdownManager.wait_for_drain(
                exclude_self=multi_worker_drain.is_requester(self.pid)
            )
            multi_worker_drain.complete(self.pid, drained)
            return drained

        async def _serve(self) -> None:
            self._drain_loop = asyncio.get_running_loop()
            if multi_worker_drain is not None:
                GracefulShutdownManager.configure_multi_worker_drain(multi_worker_drain)
                self._start_multi_worker_drain()
            if self.config.limit_max_requests in (None, sys.maxsize):
                await super()._serve()
                return

            self.config.app = self.wsgi
            server: Final = RecyclingUvicornServer(self.config)
            self._install_sigquit_handler()
            await server.serve(sockets=self.sockets)
            if not server.started:
                sys.exit(Arbiter.WORKER_BOOT_ERROR)

    return GracefulShutdownUvicornWorker
