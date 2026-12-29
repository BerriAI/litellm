import asyncio
import functools
import threading
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar
from typing import Final, Protocol

import anyio
import anyio.to_thread
from typing_extensions import ParamSpec, TypeVar

T_ParamSpec = ParamSpec("T_ParamSpec")
T_Retval = TypeVar("T_Retval")


def function_has_argument(function: Callable[..., object], arg_name: str) -> bool:
    """Helper function to check if a function has a specific argument."""
    import inspect

    signature: Final = inspect.signature(function)
    return arg_name in signature.parameters


def asyncify(
    function: Callable[T_ParamSpec, T_Retval],
    *,
    cancellable: bool = False,
    limiter: anyio.CapacityLimiter | None = None,
) -> Callable[T_ParamSpec, Awaitable[T_Retval]]:
    """
    Take a blocking function and create an async one that receives the same
    positional and keyword arguments, and that when called, calls the original function
    in a worker thread using `anyio.to_thread.run_sync()`.

    If the `cancellable` option is enabled and the task waiting for its completion is
    cancelled, the thread will still run its course but its return value (or any raised
    exception) will be ignored.

    ## Arguments
    - `function`: a blocking regular callable (e.g. a function)
    - `cancellable`: `True` to allow cancellation of the operation
    - `limiter`: capacity limiter to use to limit the total amount of threads running
        (if omitted, the default limiter is used)

    ## Return
    An async function that takes the same positional and keyword arguments as the
    original one, that when called runs the same original function in a thread worker
    and returns the result.
    """

    async def wrapper(*args: T_ParamSpec.args, **kwargs: T_ParamSpec.kwargs) -> T_Retval:
        partial_f: Final = functools.partial(function, *args, **kwargs)

        # In `v4.1.0` anyio added the `abandon_on_cancel` argument and deprecated the old
        # `cancellable` argument, so we need to use the new `abandon_on_cancel` to avoid
        # surfacing deprecation warnings.
        if function_has_argument(anyio.to_thread.run_sync, "abandon_on_cancel"):
            return await anyio.to_thread.run_sync(
                partial_f,
                abandon_on_cancel=cancellable,
                limiter=limiter,
            )

        return await anyio.to_thread.run_sync(
            partial_f,
            cancellable=cancellable,
            limiter=limiter,
        )

    return wrapper


def _error_retrieved(task: asyncio.Future[T_Retval]) -> None:
    if not task.cancelled():
        _ = task.exception()


async def gathered_in_order(awaitables: Iterable[Awaitable[T_Retval]]) -> tuple[T_Retval, ...]:
    """Every result in the order given, all running at once.

    Raises the error of the earliest failed awaitable as soon as the ones before it have finished, so the error a
    caller sees does not depend on which awaitable answers first.
    """
    running: Final = tuple(map(asyncio.ensure_future, awaitables))
    try:
        return tuple([await task for task in running])
    except asyncio.CancelledError:
        for task in running:
            _ = task.cancel()
        raise
    finally:
        for task in running:
            task.add_done_callback(_error_retrieved)


async def finish_even_if_cancelled(work: Awaitable[None]) -> None:
    task: Final = asyncio.ensure_future(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            _ = await asyncio.wait((task,))
        raise


def is_event_loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class HumanStepRunner(Protocol):
    def __call__(self, step: Callable[[], T_Retval], /) -> T_Retval: ...


_HUMAN_STEPS_RUN_BY: Final[ContextVar[HumanStepRunner | None]] = ContextVar("litellm_human_steps_run_by", default=None)


def can_block_current_thread() -> bool:
    return _HUMAN_STEPS_RUN_BY.get() is not None or (
        threading.current_thread() is threading.main_thread() and not is_event_loop_running()
    )


def wait_for_a_human(step: Callable[[], T_Retval]) -> T_Retval:
    runner: Final = _HUMAN_STEPS_RUN_BY.get()
    return step() if runner is None else runner(step)


def handing_human_steps_to(runner: HumanStepRunner, call: Callable[[], T_Retval]) -> T_Retval:
    token: Final = _HUMAN_STEPS_RUN_BY.set(runner)
    try:
        return call()
    finally:
        _HUMAN_STEPS_RUN_BY.reset(token)


def run_async_function(async_function: Callable[..., Awaitable[T_Retval]], *args: object, **kwargs: object) -> T_Retval:
    """
    Helper utility to run an async function in a sync context.
    Handles the case where there is an existing event loop running.

    Args:
        async_function (Callable): The async function to run
        *args: Positional arguments to pass to the async function
        **kwargs: Keyword arguments to pass to the async function

    Returns:
        The result of the async function execution

    Example:
        ```python
        async def my_async_func(x, y):
            return x + y

        result = run_async_function(my_async_func, 1, 2)
        ```
    """
    from concurrent.futures import ThreadPoolExecutor

    def run_in_new_loop() -> T_Retval:
        """Run the coroutine in a new event loop within this thread."""
        new_loop: Final = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(async_function(*args, **kwargs))
        finally:
            new_loop.close()
            asyncio.set_event_loop(None)

    try:
        # First, try to get the current event loop
        _ = asyncio.get_running_loop()
        # If we're already in an event loop, run in a separate thread
        # to avoid nested event loop issues
        with ThreadPoolExecutor(max_workers=1) as executor:
            future: Final = executor.submit(run_in_new_loop)
            return future.result()

    except RuntimeError:
        # No running event loop, we can safely run in this thread
        return run_in_new_loop()
