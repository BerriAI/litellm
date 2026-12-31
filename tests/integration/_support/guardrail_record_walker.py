"""A sync-only logging callback that walks the guardrail records of a request for ``WALK_SECONDS``, key by key in Python
the way a logger that serializes in its own thread reads them, and appends one JSON line per event to the file named by
``GUARDRAIL_RECORD_WALKS``: the distinct key sets it saw for each record and how many walks failed because the record
changed size while it was being read. Only requests that carry a guardrail whose name starts with ``WALKED`` are walked,
so the callback costs other requests nothing."""

import json
import os
import time
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from litellm.integrations.custom_logger import CustomLogger

WALKED: Final = "walked-"
WALK_SECONDS: Final = 1.5


def _walked_records(kwargs: Mapping[str, object]) -> list[dict[str, object]]:
    payload: Final = kwargs.get("standard_logging_object")
    records: Final = payload.get("guardrail_information") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return []
    return [
        record
        for record in list(records)
        if isinstance(record, dict) and str(record.get("guardrail_name", "")).startswith(WALKED)
    ]


class GuardrailRecordWalker(CustomLogger):
    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if not _walked_records(kwargs):
            return
        key_sets: Final[dict[str, set[tuple[str, ...]]]] = {}
        failed_walks = 0  # rebind-ok: counted across the walks
        deadline: Final = time.monotonic() + WALK_SECONDS
        while time.monotonic() < deadline:
            for record in _walked_records(kwargs):
                keys: list[str] = []
                try:
                    for key in record:
                        keys.append(key)
                except RuntimeError:
                    failed_walks += 1
                    continue
                key_sets.setdefault(str(record["guardrail_name"]), set()).add(tuple(sorted(keys)))
        line: Final = {
            "litellm_call_id": kwargs.get("litellm_call_id"),
            "call_type": kwargs.get("call_type"),
            "pid": os.getpid(),
            "failed_walks": failed_walks,
            "key_sets": {name: sorted(list(keys) for keys in sets) for name, sets in key_sets.items()},
        }
        with open(os.environ["GUARDRAIL_RECORD_WALKS"], "a", encoding="utf-8") as walks:
            walks.write(json.dumps(line) + "\n")


walker: Final = GuardrailRecordWalker()
