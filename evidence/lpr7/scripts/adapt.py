"""Adaptive router leg (round 5): multi-turn sessions through `auto_router/adaptive_router`, base vs head.

usage: adapt.py <cell> [--workers N] [--reps R]

Per variant and rep, one session of three chat turns (same litellm_session_id, growing history with the real
answers), a streamed fourth turn, a fifth turn that times out upstream (408), then a /v1/messages and a /v1/responses
turn on the same model. Variants: nolog (`"no-log": true`), twin (x-litellm-enable-message-redaction header), plain,
nologstr (`"no-log": "true"`), nologdcb (`"no-log": true` plus x-litellm-disable-callbacks: generic_api).
Writes client-<side>.jsonl; the proxy DEBUG logs carry the bandit updates; DB tables are dumped after the run.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import rig  # noqa: E402

VARIANTS = {
    "nolog": ({"no-log": True}, {}),
    "twin": ({}, rig.HDR_REDACT),
    "plain": ({}, {}),
    "nologstr": ({"no-log": "true"}, {}),
    "nologdcb": ({"no-log": True}, {rig.DCB: "generic_api"}),
}
TURNS = ("Name one planet in our solar system. One word.", "Now name a different color. One word.",
         "Finally name an ocean on Earth. One word.")


def post(base_url, key, path, body, headers):
    h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", **headers}
    t0 = time.time()
    try:
        r = httpx.post(base_url + path, json=body, headers=h, timeout=120)
        try:
            j = r.json()
        except Exception:
            j = r.text[:300]
        return r.status_code, j, dict(r.headers), round(time.time() - t0, 2)
    except Exception as e:
        return f"EXC {type(e).__name__}", str(e)[:200], {}, round(time.time() - t0, 2)


def answer_of(j):
    try:
        return j["choices"][0]["message"]["content"] or ""
    except Exception:
        return ""


def session(so, key, cell, workers, variant, rep, out):
    extra, hdrs = VARIANTS[variant]
    sid = f"{rig.NS}-{cell}{workers}w-{variant}-r{rep}"
    tag = f"a{variant}{rep}{cell}{workers}w"
    hist, recs = [], []
    for i, q in enumerate(TURNS + ("STREAM", "FAIL"), start=1):
        if q == "FAIL":  # a per-request timeout the provider cannot meet: 408, which the hook records as exhaustion
            body = {"model": "adaptive", "messages": hist + [{"role": "user", "content": f"PRM_{tag}_END one more, one word."}],
                    "litellm_session_id": sid, "timeout": 0.001, "max_tokens": 10, **extra}
        elif q == "STREAM":
            hist.append({"role": "user", "content": f"PRM_{tag}_END name a metal. One word."})
            body = {"model": "adaptive", "messages": list(hist), "litellm_session_id": sid, "max_tokens": 10, "stream": True, **extra}
            t0 = time.time()
            text, st, rh = "", None, {}
            try:
                with httpx.stream("POST", so.base_url + "/v1/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {key}", **hdrs}, timeout=120) as r:
                    st, rh = r.status_code, dict(r.headers)
                    for line in r.iter_lines():
                        if line.startswith("data: ") and line[6:].strip() not in ("", "[DONE]"):
                            try:
                                text += json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
                            except Exception:
                                pass
            except Exception as e:
                st = f"EXC {type(e).__name__}"
            hist.append({"role": "assistant", "content": text})
            recs.append({"side": so.side, "variant": variant, "rep": rep, "session": sid, "turn": i, "route": "chat-stream",
                         "status": st, "served": rh.get("x-litellm-adaptive-router-model"), "call_id": rh.get("x-litellm-call-id"),
                         "answer": text[:60], "secs": round(time.time() - t0, 2), "t": time.time()})
            time.sleep(2.5)
            continue
        else:
            hist.append({"role": "user", "content": f"PRM_{tag}_END {q}"})
            body = {"model": "adaptive", "messages": list(hist), "litellm_session_id": sid, "max_tokens": 10, **extra}
        st, j, rh, secs = post(so.base_url, key, "/v1/chat/completions", body, hdrs)
        ans = answer_of(j)
        if q not in ("FAIL",):
            hist.append({"role": "assistant", "content": ans})
        recs.append({"side": so.side, "variant": variant, "rep": rep, "session": sid, "turn": i, "route": "chat",
                     "status": st, "served": rh.get("x-litellm-adaptive-router-model"), "model_group": rh.get("x-litellm-model-group"),
                     "call_id": rh.get("x-litellm-call-id"), "answer": ans[:60], "secs": secs, "t": time.time()})
        time.sleep(2.5)
    mbody = {"model": "adaptive", "max_tokens": 10, "litellm_session_id": sid,
             "messages": [{"role": "user", "content": f"PRM_{tag}_END name a fruit. One word."}], **extra}
    st, j, rh, secs = post(so.base_url, key, "/v1/messages", mbody, hdrs)
    recs.append({"side": so.side, "variant": variant, "rep": rep, "session": sid, "turn": 6, "route": "messages", "status": st,
                 "served": rh.get("x-litellm-adaptive-router-model"), "call_id": rh.get("x-litellm-call-id"),
                 "answer": json.dumps(j)[:80], "secs": secs, "t": time.time()})
    time.sleep(2.5)
    rbody = {"model": "adaptive", "max_output_tokens": 16, "input": f"PRM_{tag}_END name a tree. One word.", **extra}
    st, j, rh, secs = post(so.base_url, key, "/v1/responses", rbody, hdrs)
    recs.append({"side": so.side, "variant": variant, "rep": rep, "session": sid, "turn": 7, "route": "responses", "status": st,
                 "served": rh.get("x-litellm-adaptive-router-model"), "call_id": rh.get("x-litellm-call-id"),
                 "answer": json.dumps(j)[:80], "secs": secs, "t": time.time()})
    time.sleep(2.5)
    with open(out / f"client-{so.side}.jsonl", "a") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    return recs


def dump_tables(so, out):
    q = ("select table_name from information_schema.tables where table_schema='public' and "
         "(table_name ilike '%adaptive%' or table_name ilike '%bandit%' or table_name ilike '%router%')")
    names = rig.docker("exec", rig.PG_CONTAINERS[so.side], "psql", "-U", "llmproxy", "-d", so.db, "-At", "-c", q, check=False).stdout.split()
    res = {}
    for t in names:
        r = rig.docker("exec", rig.PG_CONTAINERS[so.side], "psql", "-U", "llmproxy", "-d", so.db, "-At", "-c",
                       f'select coalesce(json_agg(row_to_json(t)),\'[]\') from (select * from "{t}") t', check=False)
        try:
            res[t] = json.loads(r.stdout or "[]")
        except Exception:
            res[t] = {"error": (r.stdout + r.stderr)[-300:]}
    (out / f"tables-{so.side}.json").write_text(json.dumps(res, default=str, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--side", default="")
    a = ap.parse_args()
    bh = rig.start_blackhole()
    sides = {}
    try:
        out, creds, sides = rig.boot(a.cell, a.workers, a.side)
        variants = [v for v in a.variants.split(",") if v in VARIANTS]
        keys = {s: {v: so.key(f"{a.cell}{a.workers}w-{v}") for v in variants} for s, so in sides.items()}
        for rep in range(a.reps):
            for v in variants:
                with ThreadPoolExecutor(len(sides)) as ex:
                    futs = {s: ex.submit(session, so, keys[s][v], a.cell, a.workers, v, rep, out) for s, so in sides.items()}
                for s, f in futs.items():
                    rig.log(v, rep, s, [(r["turn"], r["status"], r["served"]) for r in f.result()])
        rig.log("waiting 25s for flushes")
        time.sleep(25)
        for so in sides.values():
            dump_tables(so, out)
            rig.collect(so, out)
    finally:
        for so in sides.values():
            so.stop()
        bh.set()
        rig.log("stopped", a.cell)


if __name__ == "__main__":
    main()
