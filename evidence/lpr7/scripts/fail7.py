"""Failure-mode leg, PR 58679 round 7 (Mac run): head d208bd063d2 vs base 54648499a11, no_log_mode: redact,
same config and order on both sides, callbacks prometheus, generic_api, otel, lpr_cb, langfuse, datadog.

F0 unauthenticated requests carrying x-litellm-disable-callbacks to a silent model on both routes (must be refused).
F1 hostile volume, per-request isolation of the shadow's litellm_disabled_callbacks: 48 concurrent no-log requests to a
   silent model on one side at a time, interleaved over four keys: header only (f?h), key list ["datadog"] plus the
   header (f?k), the mixed key list MIX plus the header (f?b), and neither (f?n); /v1/responses then /v1/messages.
F2 transient Postgres fault: both Postgres paused while no-log requests with the header and a key list run on both
   routes (and a header twin), then unpaused, then recovered controls.
F3 slow primary with an answering shadow, and a shadow that never answers, each with the header and a key list.
F4 hostile list: a key list of 20000 non-string entries then "datadog", and a list nested 60 deep then "datadog",
   10 sequential no-log requests each with the header, latency and destinations compared.
MIX = ["datadog", 123, None, ["langfuse"], {"name": "langfuse"}, 2.5, True]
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

CELL = "fail7"
W = 1
rig.CELL_SETTINGS[CELL] = {
    "litellm": rig.REDACT,
    "callbacks": rig.WHOLE_CB,
    "langfuse": True,
    "models": """  - model_name: slow-silent
    litellm_params: {model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/BLACKHOLE_BASE, timeout: 8, max_retries: 0, silent_model: gpt-shadow}
""",
}
R, M = "/v1/responses", "/v1/messages"
DCB = {rig.DCB: "generic_api"}
PAUSE = [PG_CONTAINERS["base"], PG_CONTAINERS["head"]]
KL = {"metadata": {"litellm_disabled_callbacks": ["datadog"]}}
KB = {"metadata": {"litellm_disabled_callbacks": rig.MIX}}
_DEEP = "datadog"
for _ in range(60):
    _DEEP = [_DEEP]
KH = {"metadata": {"litellm_disabled_callbacks": [*range(20000), "datadog"]}}
KD = {"metadata": {"litellm_disabled_callbacks": [_DEEP, "datadog"]}}


def resp_body(tag, model="gpt-silent", nolog=True):
    d = {"model": model, "input": PROMPT.format(tag=tag), "max_output_tokens": 20, "instructions": "SYS_" + tag + "_END be brief"}
    if nolog is not None:
        d["no-log"] = nolog
    return d


def msgs_body(tag, model="gpt-silent", nolog=True):
    d = {"model": model, "max_tokens": 20, "system": "SYS_" + tag + "_END be brief",
         "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}]}
    if nolog is not None:
        d["no-log"] = nolog
    return d


def main():
    out = OUT / f"{CELL}-{W}w"
    rig.move_aside(out)
    out.mkdir(parents=True)
    creds = dotenv(rig.ENV_KEYS)
    master = f"sk-{rig.NS}-" + secrets.token_hex(16)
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
        # F0 unauthenticated, with the header
        for n, path, fn in (("u1", R, resp_body), ("u2", M, msgs_body)):
            for s, so in sides.items():
                r = httpx.post(so.base_url + path, json=fn(f"{n}{CELL}{W}w"), headers={**DCB, "Content-Type": "application/json"}, timeout=60)
                rec(s, n, {"status": r.status_code, "body": r.text[:200]})
            log(n, {s: results[s][n][-1]["status"] for s in sides})
        # F1 hostile volume, four keys interleaved, one side at a time
        for n, path, fn in (("f1", R, resp_body), ("f2", M, msgs_body)):
            for s, so in sides.items():
                keys = {"h": (so.key(f"{CELL}{W}w-{n}h"), DCB), "k": (so.key(f"{CELL}{W}w-{n}k", KL), DCB),
                        "b": (so.key(f"{CELL}{W}w-{n}b", KB), DCB), "n": (so.key(f"{CELL}{W}w-{n}n"), {})}
                order = "hkbn" * 12
                jobs = [(c, keys[c][0], keys[c][1], f"{n}{c}{i}{CELL}{W}w") for i, c in enumerate(order)]
                with ThreadPoolExecutor(48) as ex:
                    rs = list(ex.map(lambda j: call(so.base_url, j[1], path, fn(j[3]), j[2], False, timeout=180), jobs))
                for j, r in zip(jobs, rs):
                    results[s].setdefault(n + j[0], []).append(r)
                log(n, s, sorted(Counter(str(r["status"]) for r in rs).items()))
        # F2 Postgres paused
        cases = (("g1", R, resp_body, True, DCB, KL), ("g2", M, msgs_body, True, DCB, KL), ("g3", R, resp_body, None, {**rig.HDR_REDACT, **DCB}, KL),
                 ("g4", R, resp_body, True, DCB, KB), ("g5", M, msgs_body, True, DCB, KB), ("g6", R, resp_body, True, DCB, None))
        keys = {s: {n: so.key(f"{CELL}{W}w-{n}", kx) for n, *_rest, kx in cases} for s, so in sides.items()}
        for s, so in sides.items():
            for n, *_ in cases:
                httpx.get(so.base_url + "/v1/models", headers={"Authorization": f"Bearer {keys[s][n]}"}, timeout=30)
        for name in PAUSE:
            docker("pause", name)
        notes.append(f"F2 paused at {time.strftime('%H:%M:%S')}")
        try:
            for n, path, fn, nolog, hdr, _kx in cases:
                tag = f"{n}{CELL}{W}w"
                with ThreadPoolExecutor(2) as ex:
                    futs = {s: ex.submit(call, so.base_url, keys[s][n], path, fn(tag, "gpt-silent", nolog), hdr, False, 90) for s, so in sides.items()}
                for s, f in futs.items():
                    rec(s, n, f.result())
                log(n, {s: results[s][n][-1]["status"] for s in sides})
            time.sleep(8)
        finally:
            for name in PAUSE:
                docker("unpause", name)
            notes.append(f"F2 unpaused at {time.strftime('%H:%M:%S')}")
        time.sleep(35)
        for n, path, fn, nolog, hdr, _kx in cases:
            tag = f"{n}rec{CELL}{W}w"
            for s, so in sides.items():
                rec(s, n + "_recovered", call(so.base_url, keys[s][n], path, fn(tag, "gpt-silent", nolog), hdr, False))
            log(n + "_recovered", {s: results[s][n + "_recovered"][-1]["status"] for s in sides})
        # F3 slow primary with answering shadow; shadow that never answers
        for n, path, fn, model, nolog, hdr, kx in (("k1", R, resp_body, "slow-silent", True, DCB, KL), ("k2", M, msgs_body, "slow-silent", True, DCB, KL),
                                                   ("k3", R, resp_body, "gpt-silent-slow", True, DCB, KL), ("k4", M, msgs_body, "gpt-silent-slow", True, DCB, KL),
                                                   ("k5", R, resp_body, "gpt-silent-slow", True, DCB, KB), ("k6", R, resp_body, "slow-silent", True, DCB, KB)):
            tag = f"{n}{CELL}{W}w"
            with ThreadPoolExecutor(2) as ex:
                futs = {s: ex.submit(call, so.base_url, so.key(f"{CELL}{W}w-{n}", kx), path, fn(tag, model, nolog), hdr, False, 90) for s, so in sides.items()}
            for s, f in futs.items():
                rec(s, n, f.result())
            log(n, {s: (results[s][n][-1]["status"], results[s][n][-1].get("secs")) for s in sides})
        # F4 hostile list sizes and depth, 10 sequential requests per key and side
        for n, kx in (("x1", KH), ("x2", KD)):
            ks = {s: so.key(f"{CELL}{W}w-{n}", kx) for s, so in sides.items()}
            for i in range(10):
                tag = f"{n}r{i}{CELL}{W}w"
                with ThreadPoolExecutor(2) as ex:
                    futs = {s: ex.submit(call, so.base_url, ks[s], R, resp_body(tag), DCB, False, 90) for s, so in sides.items()}
                for s, f in futs.items():
                    rec(s, n, f.result())
            log(n, {s: [(r["status"], r.get("secs")) for r in results[s][n]] for s in sides})
        log("waiting 40s for slow shadows, batch writes and span export")
        time.sleep(40)
        for s, so in sides.items():
            collect(so, out)
            (out / f"client-{s}.json").write_text(json.dumps(results[s], default=str, indent=1))
        (out / "notes.txt").write_text("\n".join(notes) + "\n")
    finally:
        for name in PAUSE:
            docker("unpause", name, check=False)
        for so in sides.values():
            so.stop()
        stop.set()
        log("stopped", CELL)


main()
