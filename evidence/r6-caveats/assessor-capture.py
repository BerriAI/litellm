"""Probe callback: records which kwargs fields of each success/failure event hold the prompt marker or answer marker."""
import json, os, re

from litellm.integrations.custom_logger import CustomLogger

PROMPT = re.compile(r"pm[0-9a-f]{24}")
ANSWER = re.compile(r"rq[a-z]{12}")


def _dump(value):
    try:
        return json.dumps(value, default=str)
    except Exception as e:
        return f"<unserializable {type(e).__name__}>"


def _where(value, path, out, depth=0):
    text = _dump(value)
    p, a = bool(PROMPT.search(text)), bool(ANSWER.search(text))
    if not (p or a):
        return
    if isinstance(value, dict) and depth < 3 and value:
        before = len(out)
        for k, v in value.items():
            _where(v, f"{path}.{k}", out, depth + 1)
        if len(out) > before:
            return
    out.append(f"{path}[{'P' if p else ''}{'A' if a else ''}]")


class Capture(CustomLogger):
    def _write(self, kind, kwargs, response_obj):
        hits = []
        for name, value in [*kwargs.items(), ("<response_obj>", response_obj)]:
            _where(value, name, hits)
        rec = {"kind": kind, "call_id": kwargs.get("litellm_call_id"), "hits": hits,
               "markers": sorted(set(PROMPT.findall(_dump(kwargs.get("litellm_params"))) + PROMPT.findall(_dump(kwargs.get("raw_request_typed_dict")))))}
        with open(os.environ["CAPTURE_FILE"], "a") as f:
            f.write(json.dumps(rec) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write("success", kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._write("failure", kwargs, response_obj)


handler = Capture()
