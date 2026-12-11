"""Upper bound for building module-level pydantic TypeAdapters on first use instead of at import.

Swaps pydantic.TypeAdapter for a proxy that builds on first attribute access, then times import and a first completion.
Usage: lazy_adapter_probe.py [lazy|eager]
"""

import gc, sys, time

import pydantic

Real = pydantic.TypeAdapter
built = 0


class LazyAdapter:
    def __init__(self, *args, **kwargs):
        self.__dict__["_args"] = (args, kwargs, sys._getframe(1))
        self.__dict__["_real"] = None

    def __class_getitem__(cls, item):
        return cls

    def __getattr__(self, name):
        global built
        if self._real is None:
            args, kwargs, frame = self._args
            built += 1
            self.__dict__["_real"] = Real(*args, **{"_parent_depth": 2, **kwargs})
        return getattr(self._real, name)


if (sys.argv[1] if len(sys.argv) > 1 else "lazy") == "lazy":
    pydantic.TypeAdapter = LazyAdapter
t = time.perf_counter()
import litellm

a = time.perf_counter()
r = litellm.completion(
    model="anthropic/claude-3-haiku", messages=[{"role": "user", "content": "hi"}], mock_response="x"
)
assert r.choices[0].message.content == "x"
print(f"import {(a - t) * 1e3:.0f} first call {(time.perf_counter() - a) * 1e3:.0f} adapters built {built}")
