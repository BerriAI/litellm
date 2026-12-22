"""Failure-mode leg for PR 58679 round 4 (Mac run, head 4faab94c88a vs base 54648499a11), redact mode, base vs head.

F1 slow upstream: deployment slow-up points at a socket that accepts and never answers (timeout 8s, no retries).
   The per-route slow-upstream cells e01-e15 run in the redact cell; F1 here repeats chat under the same proxies
   that then see the Postgres pause.
F2 transient Postgres fault: each side's Postgres container paused while no-log, plain and header requests run.
F3 hostile input: the no-log field the diff reads sent as 1, "true", "", [true], a 5 KB string, null, and as a
   duplicated JSON key both ways, plus a no-log request with an invalid key (unauthenticated).
Hostile volume (50 concurrent no-log requests) runs through rig.py --concurrency.
"""

import json
from collections import Counter
import secrets
import shutil
import socket
import threading
import time

import httpx

import rig
from rig import OUT, PG_CONTAINERS, PROMPT, RIG, Side, call, collect, docker, dotenv, ensure_infra, log, start_blackhole, write_config

CELL = "fail"
W = 1


def blackhole(port, stop):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen(64)
    s.settimeout(1)
    held = []
    while not stop.is_set():
        try:
            c, _ = s.accept()
            held.append(c)
        except socket.timeout:
            pass
    for c in held:
        c.close()
    s.close()


def chat_body(tag, model="gpt-mini", nolog=True):
    d = {"model": model, "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}], "max_tokens": 20}
    if nolog is not None:
        d["no-log"] = nolog
    return d


def raw_call(base_url, key, raw, timeout=60):
    r = httpx.post(base_url + "/v1/chat/completions", headers={"Authorization": f"Bearer {key}",
                   "Content-Type": "application/json"}, content=raw, timeout=timeout)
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
    import os; os.chmod(out / ".master", 0o600)
    config = write_config(CELL)
    shutil.copy(config, out / "config.yaml")
    ensure_infra()
    stop = start_blackhole()
    sides = {s: Side(s, CELL, out, creds, master, W) for s in ("base", "head")}
    results = {s: {} for s in sides}
    notes = []
    try:
        for so in sides.values():
            so.start(config)
        deadline = time.time() + 1200
        for so in sides.values():
            assert so.ready(deadline), f"{so.side} not ready"
        names = ["f01", "f02", "f03", "f04", "f05", "f06", "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17"]
        keys = {s: {n: so.key(f"{CELL}{W}w-{n}") for n in names} for s, so in sides.items()}

        def rec(s, n, r):
            results[s].setdefault(n, []).append(r)

        # F1 slow upstream
        for n, nolog, hdr in (("f01", True, {}), ("f02", None, {}), ("f03", None, rig.HDR_REDACT)):
            tag = f"{n}{CELL}{W}w"
            for s, so in sides.items():
                rec(s, n, call(so.base_url, keys[s][n], "/v1/chat/completions", chat_body(tag, "slow-up", nolog), hdr, False, timeout=60))
            log(n, {s: results[s][n][-1]["status"] for s in sides}, {s: results[s][n][-1].get("secs") for s in sides})
        # F2 Postgres paused: warm key cache first with a no-marker call
        for s, so in sides.items():
            for n in ("f04", "f05", "f06"):
                httpx.get(so.base_url + "/v1/models", headers={"Authorization": f"Bearer {keys[s][n]}"}, timeout=30)
        for name in PG_CONTAINERS.values():
            docker("pause", name)
        notes.append(f"paused at {time.strftime('%H:%M:%S')}")
        try:
            for n, nolog, hdr in (("f04", True, {}), ("f05", None, {}), ("f06", None, rig.HDR_REDACT)):
                tag = f"{n}{CELL}{W}w"
                for s, so in sides.items():
                    rec(s, n, call(so.base_url, keys[s][n], "/v1/chat/completions", chat_body(tag, "gpt-mini", nolog), hdr, False, timeout=90))
                log(n, {s: results[s][n][-1]["status"] for s in sides})
            time.sleep(5)
        finally:
            for name in PG_CONTAINERS.values():
                docker("unpause", name)
            notes.append(f"unpaused at {time.strftime('%H:%M:%S')}")
        # recovered control for the same keys
        time.sleep(35)
        for n in ("f04", "f05", "f06"):
            tag = f"{n}{CELL}{W}w"
            for s, so in sides.items():
                rec(s, n + "_recovered", call(so.base_url, keys[s][n], "/v1/chat/completions",
                                              chat_body(tag + "rec", "gpt-mini", True if n == "f04" else None),
                                              rig.HDR_REDACT if n == "f06" else {}, False))
            log(n + "_recovered", {s: results[s][n + "_recovered"][-1]["status"] for s in sides})
        # F3 hostile no-log values
        big = "x" * 5000
        for n, val in (("f10", 1), ("f11", "true"), ("f12", ""), ("f13", [True]), ("f14", big), ("f15", None)):
            tag = f"{n}{CELL}{W}w"
            body = chat_body(tag, "gpt-mini", None)
            body["no-log"] = val
            for s, so in sides.items():
                rec(s, n, call(so.base_url, keys[s][n], "/v1/chat/completions", body, {}, False))
            log(n, {s: results[s][n][-1]["status"] for s in sides})
        for n, first, last in (("f16", "false", "true"), ("f17", "true", "false")):
            tag = f"{n}{CELL}{W}w"
            raw = ('{"no-log": %s, "model": "gpt-mini", "max_tokens": 20, "messages": [{"role": "user", "content": "%s"}], '
                   '"no-log": %s}') % (first, PROMPT.format(tag=tag), last)
            for s, so in sides.items():
                rec(s, n, raw_call(so.base_url, keys[s][n], raw))
            log(n, {s: results[s][n][-1]["status"] for s in sides})
        # F4 hostile volume: 50 concurrent no-log requests on one key per side, one side at a time
        from concurrent.futures import ThreadPoolExecutor
        for s, so in sides.items():
            vkey = so.key(f"{CELL}{W}w-f20")
            tag = f"f20{CELL}{W}w"
            with ThreadPoolExecutor(50) as ex:
                rs = list(ex.map(lambda _i: call(so.base_url, vkey, "/v1/chat/completions", chat_body(tag), {}, False, timeout=180), range(50)))
            results[s]["f20"] = rs
            log("f20", s, sorted(Counter(str(r["status"]) for r in rs).items()))
        # F5 post-setup failure: the key's rpm limit (rate limiter pre-call hook) answers 429 after a warm-up call
        for n, nolog, hdr in (("f30", True, {}), ("f31", None, rig.HDR_REDACT), ("f32", None, {})):
            tag = f"{n}{CELL}{W}w"
            for s, so in sides.items():
                k = so.key(f"{CELL}{W}w-{n}", {"rpm_limit": 1})
                warm = call(so.base_url, k, "/v1/chat/completions",
                            {"model": "gpt-mini", "max_tokens": 5, "messages": [{"role": "user", "content": "warm-up, say ok"}]}, {}, False)
                rec(s, n + "_warm", warm)
                rec(s, n, call(so.base_url, k, "/v1/chat/completions", chat_body(tag, "gpt-mini", nolog), hdr, False))
            log(n, {s: (results[s][n + "_warm"][-1]["status"], results[s][n][-1]["status"]) for s in sides})
        # F8 /v1/responses follow-up with previous_response_id on a chat-translated model (declared Low caveat)
        for n, nolog, hdr, model in (("f40", True, {}, "claude-haiku"), ("f41", None, rig.HDR_REDACT, "claude-haiku"),
                                     ("f42", None, {}, "claude-haiku"), ("f43", True, {}, "gpt-native-resp"),
                                     ("f44", None, rig.HDR_REDACT, "gpt-native-resp"), ("f45", None, {}, "gpt-native-resp")):
            tag = f"{n}{CELL}{W}w"
            extra = {"no-log": True} if nolog else {}
            for s, so in sides.items():
                k = so.key(f"{CELL}{W}w-{n}")
                r1 = call(so.base_url, k, "/v1/responses", {"model": model, "input": PROMPT.format(tag=tag),
                                                               "max_output_tokens": 30, **extra}, hdr, False)
                rec(s, n + "_t1", r1)
                rid = r1["body"].get("id") if isinstance(r1.get("body"), dict) else None
                time.sleep(6)
                # the follow-up itself is a plain request: the docs claim covers a follow-up to a no-log turn
                rec(s, n, call(so.base_url, k, "/v1/responses", {"model": model, "input": "Now reply with the word done.",
                                                                   "previous_response_id": rid, "max_output_tokens": 30}, hdr, False))
            log(n, {s: (results[s][n + "_t1"][-1]["status"], results[s][n][-1]["status"]) for s in sides})
        # F8b chain: plain turn 1, no-log turn 2 continuing turn 1, plain turn 3 continuing turn 2 (chat-translated)
        for n, model in (("f46", "claude-haiku"), ("f47", "gpt-native-resp")):
            for s, so in sides.items():
                k = so.key(f"{CELL}{W}w-{n}")
                r1 = call(so.base_url, k, "/v1/responses", {"model": model, "input": PROMPT.format(tag=f"{n}t1{CELL}{W}w"),
                                                               "max_output_tokens": 30}, {}, False)
                rec(s, n + "_t1", r1)
                time.sleep(6)
                rid1 = r1["body"].get("id") if isinstance(r1.get("body"), dict) else None
                r2 = call(so.base_url, k, "/v1/responses", {"model": model, "input": "PRM_" + f"{n}t2{CELL}{W}w" + "_END Say the word two.",
                                                               "previous_response_id": rid1, "max_output_tokens": 30, "no-log": True}, {}, False)
                rec(s, n + "_t2", r2)
                time.sleep(6)
                rid2 = r2["body"].get("id") if isinstance(r2.get("body"), dict) else None
                rec(s, n, call(so.base_url, k, "/v1/responses", {"model": model, "input": "Now reply with the word done.",
                                                                   "previous_response_id": rid2, "max_output_tokens": 30}, {}, False))
            log(n, {s: (results[s][n + "_t1"][-1]["status"], results[s][n + "_t2"][-1]["status"], results[s][n][-1]["status"]) for s in sides})
        # unauthenticated no-log request
        tag = f"f18{CELL}{W}w"
        for s, so in sides.items():
            rec(s, "f18", call(so.base_url, "<redacted>", "/v1/chat/completions", chat_body(tag), {}, False))
        log("f18", {s: results[s]["f18"][-1]["status"] for s in sides})
        time.sleep(25)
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
