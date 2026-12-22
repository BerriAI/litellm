"""F4 only, sides in reverse order (head first), two rounds. Failure-mode leg, PR 58679 round 5 (Mac run): head e1b491a9e87 vs base 54648499a11, no_log_mode: redact,
same config and order on both sides, callbacks prometheus, generic_api, otel, lpr_cb, langfuse, datadog.

F1 hostile volume, per-request isolation of the shadow's callback-disable header: 40 concurrent no-log /v1/responses
   requests to a silent model on one side at a time, 20 sending x-litellm-disable-callbacks: generic_api (key f1h)
   and 20 without it (key f1n), interleaved; then the same on /v1/messages (f2h, f2n).
F2 transient Postgres fault: base and head Postgres paused while no-log + header, no-log, header twin + header and
   plain + header requests run to the silent model on both routes, then unpaused, then recovered controls.
F3 slow primary with an answering shadow, and a shadow that never answers, each with the disable header.
F4 adaptive router under volume: 12 concurrent second turns of 12 no-log sessions and of 12 plain sessions, then
   a Postgres pause during a third no-log turn and a third plain turn.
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

CELL = "fail5b"
W = 1
rig.CELL_SETTINGS[CELL] = {
    "litellm": rig.REDACT,
    "callbacks": rig.WHOLE_CB,
    "langfuse": True,
    "env": {"LITELLM_LOG": "DEBUG"},
    "models": rig.ADAPT_MODELS + """  - model_name: slow-silent
    litellm_params: {model: openai/gpt-4.1-mini, api_key: os.environ/OPENAI_API_KEY, api_base: os.environ/BLACKHOLE_BASE, timeout: 8, max_retries: 0, silent_model: gpt-shadow}
""",
}
R, M, C = "/v1/responses", "/v1/messages", "/v1/chat/completions"
DCB = {rig.DCB: "generic_api"}
PAUSE = [PG_CONTAINERS["base"], PG_CONTAINERS["head"]]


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
        # F4 adaptive router under volume and a Postgres pause
        for rnd, s in enumerate(("head", "base", "head", "base")):
            so = sides[s]
            kn, kp = so.key(f"{CELL}{W}w-a1r{rnd}"), so.key(f"{CELL}{W}w-a2r{rnd}")

            def turn(args):
                key, nolog, i, turn_no, history = args
                tag = f"a{'n' if nolog else 'p'}{i}t{turn_no}{CELL}{W}w"
                msgs = history + [{"role": "user", "content": f"PRM_{tag}_END name a color. One word."}]
                body = {"model": "adaptive", "messages": msgs, "litellm_session_id": f"{rig.NS}-{CELL}-r{rnd}-{'n' if nolog else 'p'}{i}", "max_tokens": 8}
                if nolog:
                    body["no-log"] = True
                r = httpx.post(so.base_url + C, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=120)
                ans = r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else ""
                return {"status": r.status_code, "served": r.headers.get("x-litellm-adaptive-router-model"), "answer": ans,
                        "msgs": msgs + [{"role": "assistant", "content": ans}]}

            first = {}
            with ThreadPoolExecutor(24) as ex:
                jobs = [(kn, True, i, 1, []) for i in range(12)] + [(kp, False, i, 1, []) for i in range(12)]
                for j, r in zip(jobs, ex.map(turn, jobs)):
                    first[(j[1], j[2])] = r
            time.sleep(3)
            with ThreadPoolExecutor(24) as ex:
                jobs = [(kn, True, i, 2, first[(True, i)]["msgs"]) for i in range(12)] + [(kp, False, i, 2, first[(False, i)]["msgs"]) for i in range(12)]
                second = list(ex.map(turn, jobs))
            results[s][f"a_turn1_r{rnd}"] = [{k: v for k, v in r.items() if k != "msgs"} for r in first.values()]
            results[s][f"a_turn2_r{rnd}"] = [{k: v for k, v in r.items() if k != "msgs"} for r in second]
            log("F4 volume", rnd, s, sorted(Counter(str(r["status"]) for r in second).items()))
            time.sleep(4)
            docker("pause", PG_CONTAINERS[s])
            notes.append(f"F4 {s} paused at {time.strftime('%H:%M:%S')}")
            try:
                with ThreadPoolExecutor(2) as ex:
                    third = list(ex.map(turn, [(kn, True, 0, 3, second[0]["msgs"]), (kp, False, 0, 3, second[12]["msgs"])]))
                time.sleep(6)
            finally:
                docker("unpause", PG_CONTAINERS[s])
                notes.append(f"F4 {s} unpaused at {time.strftime('%H:%M:%S')}")
            results[s][f"a_turn3_pg_paused_r{rnd}"] = [{k: v for k, v in r.items() if k != "msgs"} for r in third]
            log("F4 paused", rnd, s, [r["status"] for r in third])
        time.sleep(30)
        from adapt import dump_tables
        for s, so in sides.items():
            dump_tables(so, out)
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
