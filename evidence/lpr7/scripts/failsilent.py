"""Failure-mode leg for the generic mirror (silent-model shadow of /v1/responses and /v1/messages), PR 58679 round 4.

Mac run, head 5060c7f39d0 vs base 54648499a11, no_log_mode: redact, same config and order on both sides.
FS1 hostile volume: 50 concurrent no-log /v1/responses and 50 concurrent no-log /v1/messages requests to a model
    with silent_model, one key per side, one side at a time. Count statuses, outbound wire requests (primary +
    shadow) and spend rows, and look for the prompt marker in every row.
FS2 transient Postgres fault: both Postgres containers paused while a no-log, a plain and a header-twin request to
    the silent model run on each route, then unpaused, then recovered controls.
FS3 hostile no-log values on the silent model (/v1/responses): 1, "true", "", [true], a 5 KB string, null, and the
    duplicated JSON key in both orders.
FS4 slow primary: the primary deployment points at a socket that never answers (timeout 8 s, no retries) while its
    silent model answers; no-log and header twin on both routes.
"""

import json
import os
import secrets
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx

import rig
from rig import OUT, PG_CONTAINERS, PROMPT, Side, call, collect, docker, dotenv, ensure_infra, log, start_blackhole, write_config

CELL = "failsilent"
W = 1
rig.CELL_SETTINGS[CELL] = {
    "litellm": rig.REDACT,
    "models": """  - model_name: slow-silent
    litellm_params: {model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/BLACKHOLE_BASE, timeout: 8, max_retries: 0, silent_model: gpt-shadow}
""",
}
R, M = "/v1/responses", "/v1/messages"


def resp_body(tag, model="gpt-silent", nolog=True):
    d = {"model": model, "input": PROMPT.format(tag=tag), "max_output_tokens": 20,
         "instructions": "SYS_" + tag + "_END be brief"}
    if nolog is not None:
        d["no-log"] = nolog
    return d


def msgs_body(tag, model="gpt-silent", nolog=True):
    d = {"model": model, "max_tokens": 20, "system": "SYS_" + tag + "_END be brief",
         "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}]}
    if nolog is not None:
        d["no-log"] = nolog
    return d


def raw_call(base_url, key, path, raw, timeout=60):
    r = httpx.post(base_url + path, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                   content=raw, timeout=timeout)
    try:
        j = r.json()
    except Exception:
        j = r.text[:300]
    return {"status": r.status_code, "headers": sorted(dict(r.headers)), "call_id": r.headers.get("x-litellm-call-id"),
            "answer_has_resp_marker": False, "body": j}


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
    notes = []

    def rec(s, n, r):
        results[s].setdefault(n, []).append(r)

    try:
        for so in sides.values():
            so.start(config)
        deadline = time.time() + 1200
        for so in sides.values():
            assert so.ready(deadline), f"{so.side} not ready"
        # FS1 hostile volume, one side at a time
        for n, path, fn in (("v1", R, resp_body), ("v2", M, msgs_body)):
            tag = f"{n}{CELL}{W}w"
            for s, so in sides.items():
                k = so.key(f"{CELL}{W}w-{n}")
                with ThreadPoolExecutor(50) as ex:
                    rs = list(ex.map(lambda _i: call(so.base_url, k, path, fn(tag), {}, False, timeout=180), range(50)))
                results[s][n] = rs
                log(n, s, sorted(Counter(str(r["status"]) for r in rs).items()))
        # FS2 Postgres paused
        cases = (("g1", R, resp_body, True, {}), ("g2", R, resp_body, None, {}), ("g3", R, resp_body, None, rig.HDR_REDACT),
                 ("g4", M, msgs_body, True, {}), ("g5", M, msgs_body, None, {}), ("g6", M, msgs_body, None, rig.HDR_REDACT))
        keys = {s: {n: so.key(f"{CELL}{W}w-{n}") for n, *_ in cases} for s, so in sides.items()}
        for s, so in sides.items():
            for n, *_ in cases:
                httpx.get(so.base_url + "/v1/models", headers={"Authorization": f"Bearer {keys[s][n]}"}, timeout=30)
        for name in PG_CONTAINERS.values():
            docker("pause", name)
        notes.append(f"paused at {time.strftime('%H:%M:%S')}")
        try:
            for n, path, fn, nolog, hdr in cases:
                tag = f"{n}{CELL}{W}w"
                for s, so in sides.items():
                    rec(s, n, call(so.base_url, keys[s][n], path, fn(tag, "gpt-silent", nolog), hdr, False, timeout=90))
                log(n, {s: results[s][n][-1]["status"] for s in sides})
            time.sleep(8)
        finally:
            for name in PG_CONTAINERS.values():
                docker("unpause", name)
            notes.append(f"unpaused at {time.strftime('%H:%M:%S')}")
        time.sleep(35)
        for n, path, fn, nolog, hdr in cases:
            tag = f"{n}rec{CELL}{W}w"
            for s, so in sides.items():
                rec(s, n + "_recovered", call(so.base_url, keys[s][n], path, fn(tag, "gpt-silent", nolog), hdr, False))
            log(n + "_recovered", {s: results[s][n + "_recovered"][-1]["status"] for s in sides})
        # FS3 hostile no-log values on the silent model
        big = "x" * 5000
        for n, val in (("h1", 1), ("h2", "true"), ("h3", ""), ("h4", [True]), ("h5", big), ("h6", None)):
            tag = f"{n}{CELL}{W}w"
            body = resp_body(tag, nolog=None)
            body["no-log"] = val
            for s, so in sides.items():
                rec(s, n, call(so.base_url, so.key(f"{CELL}{W}w-{n}"), R, body, {}, False))
            log(n, {s: results[s][n][-1]["status"] for s in sides})
        for n, first, last in (("h7", "false", "true"), ("h8", "true", "false")):
            tag = f"{n}{CELL}{W}w"
            raw = ('{"no-log": %s, "model": "gpt-silent", "max_output_tokens": 20, "input": "%s", "no-log": %s}'
                   % (first, PROMPT.format(tag=tag), last))
            for s, so in sides.items():
                rec(s, n, raw_call(so.base_url, so.key(f"{CELL}{W}w-{n}"), R, raw))
            log(n, {s: results[s][n][-1]["status"] for s in sides})
        # FS4 slow primary, answering shadow
        for n, path, fn, nolog, hdr in (("k1", R, resp_body, True, {}), ("k2", R, resp_body, None, rig.HDR_REDACT),
                                        ("k3", M, msgs_body, True, {}), ("k4", M, msgs_body, None, rig.HDR_REDACT)):
            tag = f"{n}{CELL}{W}w"
            for s, so in sides.items():
                rec(s, n, call(so.base_url, so.key(f"{CELL}{W}w-{n}"), path, fn(tag, "slow-silent", nolog), hdr, False, timeout=90))
            log(n, {s: (results[s][n][-1]["status"], results[s][n][-1].get("secs")) for s in sides})
        time.sleep(30)
        for s, so in sides.items():
            collect(so, out)
            (out / f"client-{s}.json").write_text(json.dumps(results[s], default=str, indent=1))
        (out / "notes.txt").write_text("\n".join(notes) + "\n")
    finally:
        for name in PG_CONTAINERS.values():
            docker("unpause", name, check=False)
        for so in sides.values():
            so.stop()
        stop.set()
        log("stopped", CELL)


main()
