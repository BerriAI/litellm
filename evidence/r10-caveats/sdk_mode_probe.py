"""Does litellm.no_log_mode = "redact" change anything for a Python SDK call that sends no-log?"""

import asyncio
import os
import sys

import litellm
from litellm.integrations.custom_logger import CustomLogger


class Recorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        msgs = kwargs.get("messages")
        self.events.append(("success", str(msgs)[:80]))


async def run(mode: str, no_log: bool) -> list[tuple[str, str]]:
    rec = Recorder()
    litellm.callbacks = [rec]
    litellm.no_log_mode = mode  # type: ignore[assignment]
    extra = {"no-log": True} if no_log else {}
    await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "secret prompt marker sdkprobe42"}],
        mock_response="ok",
        **extra,
    )
    await asyncio.sleep(1.5)
    return rec.events


async def main() -> None:
    print("litellm file:", litellm.__file__)
    print("has no_log_mode:", hasattr(litellm, "no_log_mode"))
    for mode, no_log in (("skip", False), ("skip", True), ("redact", True)):
        events = await run(mode, no_log)
        print(f"mode={mode} no-log={no_log} events={events}")


asyncio.run(main())
sys.stdout.flush()
os._exit(0)
