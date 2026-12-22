"""Cold storage leg for PR 58679 round 4 (Mac run): `cold_storage_custom_logger: s3_v2` against MinIO, redact mode.

A /v1/responses no-log turn on a chat-translated model (claude-haiku) and on a native Responses model, then a plain
follow-up with previous_response_id; header twin and plain controls. Base vs head, same config and order.
"""

import json
import os
import secrets
import shutil
import time

import rig
from rig import OUT, PROMPT, Side, call, collect, dotenv, ensure_infra, log, start_blackhole, write_config

CELL = "s3cold"  # starts with s3 so the rig passes the MinIO credentials
W = 1
rig.CELL_SETTINGS[CELL] = {
    "litellm": rig.REDACT + rig.S3_PARAMS + "  cold_storage_custom_logger: s3_v2\n",
    "callbacks": '["prometheus", "generic_api", "otel", "lpr_cb.handler", "s3_v2"]',
}


def main():
    out = OUT / f"{CELL}-{W}w"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    creds = dotenv(rig.ENV_KEYS)
    master = "RIGKEY-" + secrets.token_hex(16)
    (out / ".master").write_text(master)
    os.chmod(out / ".master", 0o600)
    config = write_config(CELL)
    shutil.copy(config, out / "config.yaml")
    ensure_infra()
    stop = start_blackhole()
    sides = {s: Side(s, CELL, out, creds, master, W) for s in ("base", "head")}
    results = {s: {} for s in sides}

    def rec(s, n, r):
        results[s].setdefault(n, []).append(r)

    try:
        for so in sides.values():
            so.start(config)
        deadline = time.time() + 1200
        for so in sides.values():
            assert so.ready(deadline), f"{so.side} not ready"
        for n, nolog, hdr, model in (("c40", True, {}, "claude-haiku"), ("c41", None, rig.HDR_REDACT, "claude-haiku"),
                                     ("c42", None, {}, "claude-haiku"), ("c43", True, {}, "gpt-native-resp"),
                                     ("c44", None, rig.HDR_REDACT, "gpt-native-resp"), ("c45", None, {}, "gpt-native-resp")):
            tag = f"{n}{CELL}{W}w"
            extra = {"no-log": True} if nolog else {}
            for s, so in sides.items():
                k = so.key(f"{CELL}{W}w-{n}")
                r1 = call(so.base_url, k, "/v1/responses", {"model": model, "input": PROMPT.format(tag=tag),
                                                               "max_output_tokens": 30, **extra}, hdr, False)
                rec(s, n + "_t1", r1)
                rid = r1["body"].get("id") if isinstance(r1.get("body"), dict) else None
                time.sleep(8)
                rec(s, n, call(so.base_url, k, "/v1/responses", {"model": model, "input": "Repeat the PRM_..._END tag from my previous message exactly. If you cannot see one, reply NONE.",
                                                                   "previous_response_id": rid, "max_output_tokens": 30}, hdr, False))
            log(n, {s: (results[s][n + "_t1"][-1]["status"], results[s][n][-1]["status"]) for s in sides})
        time.sleep(25)
        for s, so in sides.items():
            collect(so, out)
            (out / f"client-{s}.json").write_text(json.dumps(results[s], default=str, indent=1))
    finally:
        for so in sides.values():
            so.stop()
        stop.set()
        log("stopped", CELL)


main()
