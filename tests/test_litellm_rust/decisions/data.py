from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import litellm
from tests.test_litellm_rust.support.recording_server import RecordingServer
from tests.test_litellm_rust.support.routing import call_public

Format: TypeAlias = Literal["openai", "system_one"]

API_KEY: Final = "<API_KEY>"
USER_INFO: Final = "user:pw"

OPENAI_REPLY: Final = MappingProxyType(
    {
        "id": "dec_1",
        "model": "judge-1",
        "answers": [{"type": "predicate", "name": None, "probability": 0.75}],
        "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
    }
)
SYSTEM_ONE_REPLY: Final = MappingProxyType(
    {
        "model": "judge-1",
        "answers": {"is_it": {"type": "noul", "noul": 0.75}},
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }
)
OPENAI_CALL: Final = MappingProxyType(
    {
        "model": "openai/judge",
        "input": "the ticket",
        "questions": [{"type": "predicate", "instructions": "Is it urgent?"}],
    }
)
SYSTEM_ONE_CALL: Final = MappingProxyType(
    {
        "model": "typesafe/judge",
        "state": "the ticket",
        "questions": {"is_it": {"type": "noul", "instructions": "Is it urgent?"}},
    }
)
CALLS: Final[Mapping[Format, Mapping[str, object]]] = MappingProxyType(
    {"openai": OPENAI_CALL, "system_one": SYSTEM_ONE_CALL}
)
REPLIES: Final[Mapping[Format, Mapping[str, object]]] = MappingProxyType(
    {"openai": OPENAI_REPLY, "system_one": SYSTEM_ONE_REPLY}
)


async def call(
    server: RecordingServer,
    request_format: Format,
    *,
    asynchronous: bool,
    **changes: object,  # kwargs-ok: the public call's own arguments
) -> object:
    sync, asynchronous_entry = (
        (litellm.decisions, litellm.adecisions)
        if request_format == "openai"
        else (litellm.systemone, litellm.asystemone)
    )
    return await call_public(
        sync, asynchronous_entry, CALLS[request_format], server, asynchronous=asynchronous, **changes
    )
