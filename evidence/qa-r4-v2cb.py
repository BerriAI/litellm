"""An admin's own CustomLoggerV2 that opts out of no-log requests (honors_no_log=True), as the v2 user guide shows.
It appends one line per attempt it receives: call id, call type, model, outcome, key alias.
litellm_settings.callbacks refuses a CustomLoggerV2 instance on main ("neither a CustomLogger instance nor a callable"),
so this module puts the instance in litellm.callbacks itself when the proxy imports it, as the guide's quick start does,
and gives the config entry a no-op CustomLogger."""
import json, os

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CustomLoggerV2, Field, Hook, Selection, on


class NoLogHonoringLog(CustomLoggerV2):
    selection = Selection(name="qa_v2_honors_no_log", honors_no_log=True)

    @on(Hook.attempt_ended, reads={Field.model, Field.outcome, Field.logged_key_identity})
    def record(self, view, ctx):
        call = ctx.call
        rec = {
            "call_id": call.ids.call_id if call else None,
            "call_type": call.kind.call_type if call else None,
            "route": call.kind.route if call else None,
            "model": getattr(view, "model", None),
            "outcome": str(getattr(view, "outcome", None)),
            "key_alias": getattr(getattr(view, "logged_key_identity", None), "key_alias", None),
        }
        with open(os.environ["QA_V2_FILE"], "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


litellm.logging_callback_manager.add_litellm_callback(NoLogHonoringLog())
handler = CustomLogger()
