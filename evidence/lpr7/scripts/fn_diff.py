"""In-process differential of _callback_names (and the primary's normaliser) over a corpus of input shapes, one tree per
process. Function proof only, not a live leg. usage: fn_diff.py <out.json>"""
import json
import sys
from collections import deque

import litellm
from litellm.router_rust.invoke import endpoints as ep
from litellm.litellm_core_utils.initialize_dynamic_callback_params import initialize_standard_callback_dynamic_params


def gen():
    yield "datadog"


CORPUS = {
    "absent": None, "str": "datadog", "comma_str": "datadog,langfuse", "empty_list": [], "all_str": ["datadog", "langfuse"],
    "int_mix": ["datadog", 123], "float_mix": ["datadog", 1.5], "bool_mix": ["datadog", True], "null_mix": ["datadog", None],
    "nested_list": ["datadog", ["langfuse"]], "object": ["datadog", {"name": "langfuse"}], "only_nonstr": [123, None],
    "nested_only": [["datadog"]], "object_only": [{"datadog": True}], "ws_case": [" DataDog ", 7, "Langfuse"],
    "big": [*range(1000), "datadog"], "long_str": ["z" * 5000, 1, "datadog"], "bytes_mix": ["datadog", b"langfuse"],
    "tuple": ("datadog", 1), "set": {"datadog"}, "frozenset": frozenset({"datadog"}), "deque": deque(["datadog", 1]),
    "dict": {"datadog": 1}, "int": 5, "bool": True, "float": 1.5, "bytes": b"datadog", "generator": "GEN",
    "dict_keys": "DICTKEYS", "nan_mix": ["datadog", float("nan")], "str_subclass": "STRSUB",
}


class S(str):
    pass


out = {"tree": litellm.__file__, "callback_names": {}, "primary_dyn": {}}
for name, value in CORPUS.items():
    v = gen() if value == "GEN" else ({"datadog": 1}.keys() if value == "DICTKEYS" else ([S("datadog"), 1] if value == "STRSUB" else value))
    try:
        r = ep._callback_names(v)
        out["callback_names"][name] = sorted(r) if isinstance(r, tuple) and name in ("set", "frozenset") else list(r)
    except Exception as e:  # noqa: BLE001
        out["callback_names"][name] = f"RAISES {type(e).__name__}: {e}"[:200]
    v2 = gen() if value == "GEN" else ({"datadog": 1}.keys() if value == "DICTKEYS" else ([S("datadog"), 1] if value == "STRSUB" else value))
    try:
        d = initialize_standard_callback_dynamic_params({"litellm_disabled_callbacks": v2} if v2 is not None else {})
        out["primary_dyn"][name] = d.get("litellm_disabled_callbacks", "<unset>")
    except Exception as e:  # noqa: BLE001
        out["primary_dyn"][name] = f"RAISES {type(e).__name__}: {e}"[:200]
open(sys.argv[1], "w").write(json.dumps(out, indent=1, default=repr))
print("done", litellm.__file__)
