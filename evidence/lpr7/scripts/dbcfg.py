"""DB-stored config leg for PR 58679 round 4 (Mac run): set `no_log_mode: redact` through POST /config/update with
`store_model_in_db: true` (no `no_log_mode` in the YAML) and check whether a later no-log request is logged redacted.
Base vs head, same config and order.
"""

import json
import os
import secrets
import shutil
import time

import httpx

import rig
from rig import OUT, PROMPT, Side, call, collect, dotenv, ensure_infra, log, start_blackhole, write_config

CELL = "dbcfg"
W = 1
rig.CELL_SETTINGS[CELL] = {"litellm": "", "general": "  store_model_in_db: true\n"}


def chat(tag, nolog=True):
    d = {"model": "gpt-mini", "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}], "max_tokens": 20}
    if nolog is not None:
        d["no-log"] = nolog
    return d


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
    try:
        for so in sides.values():
            so.start(config)
        deadline = time.time() + 1200
        for so in sides.values():
            assert so.ready(deadline), f"{so.side} not ready"
        keys = {s: {n: so.key(f"{CELL}{W}w-{n}") for n in ("d01", "d02", "d03", "d04")} for s, so in sides.items()}
        for s, so in sides.items():
            results[s]["d01"] = [call(so.base_url, keys[s]["d01"], "/v1/chat/completions", chat(f"d01{CELL}{W}w"), {}, False)]
        log("d01", {s: results[s]["d01"][0]["status"] for s in sides})
        for s, so in sides.items():
            r = httpx.post(so.base_url + "/config/update", headers={"Authorization": f"Bearer {master}"},
                           json={"litellm_settings": {"no_log_mode": "redact"}}, timeout=60)
            results[s]["config_update"] = [{"status": r.status_code, "body": r.text[:400]}]
            g = httpx.get(so.base_url + "/get/config/callbacks", headers={"Authorization": f"Bearer {master}"}, timeout=60)
            results[s]["config_callbacks_after"] = [{"status": g.status_code, "body": g.text[:1500]}]
        log("config/update", {s: results[s]["config_update"][0]["status"] for s in sides})
        time.sleep(70)
        for n, nolog, hdr in (("d02", True, {}), ("d03", None, rig.HDR_REDACT), ("d04", None, {})):
            for s, so in sides.items():
                results[s][n] = [call(so.base_url, keys[s][n], "/v1/chat/completions", chat(f"{n}{CELL}{W}w", nolog), hdr, False)]
            log(n, {s: results[s][n][0]["status"] for s in sides})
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
