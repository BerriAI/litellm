"""Postgres-pause rerun for PR 58679 round 4 (Mac run): the fail leg's F2 in both side orders with fresh keys.

Cycle 1 calls head before base, cycle 2 base before head. Each cycle warms its keys, pauses both Postgres
containers, sends a no-log, a plain and a header-twin chat request per side, unpauses, then checks recovery.
"""

import json
import secrets
import shutil
import time

import httpx

import rig
from rig import OUT, PG_CONTAINERS, PROMPT, Side, call, docker, dotenv, ensure_infra, log, start_blackhole, write_config

CELL = "fail"
W = 1


def chat_body(tag, nolog):
    d = {"model": "gpt-mini", "messages": [{"role": "user", "content": PROMPT.format(tag=tag)}], "max_tokens": 20}
    if nolog is not None:
        d["no-log"] = nolog
    return d


def main():
    out = OUT / "pgpause-1w"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    creds = dotenv(rig.ENV_KEYS)
    master = "RIGKEY-" + secrets.token_hex(16)
    config = write_config(CELL)
    ensure_infra()
    stop = start_blackhole()
    sides = {s: Side(s, CELL, out, creds, master, W) for s in ("base", "head")}
    results = []
    try:
        for so in sides.values():
            so.start(config)
        deadline = time.time() + 1200
        for so in sides.values():
            assert so.ready(deadline), f"{so.side} not ready"
        for cycle, order in ((1, ("head", "base")), (2, ("base", "head"))):
            cases = (("p04", True, {}), ("p05", None, {}), ("p06", None, rig.HDR_REDACT))
            keys = {s: {n: sides[s].key(f"pg{cycle}-{n}") for n, _, _ in cases} for s in order}
            for s in order:
                for n, _, _ in cases:
                    httpx.get(sides[s].base_url + "/v1/models", headers={"Authorization": f"Bearer {keys[s][n]}"}, timeout=30)
            for name in PG_CONTAINERS.values():
                docker("pause", name)
            try:
                for n, nolog, hdr in cases:
                    tag = f"{n}c{cycle}pgpause1w"
                    for s in order:
                        r = call(sides[s].base_url, keys[s][n], "/v1/chat/completions", chat_body(tag, nolog), hdr, False, timeout=90)
                        results.append({"cycle": cycle, "order": order, "case": n, "side": s, "status": r["status"],
                                        "secs": r.get("secs"), "error": (r.get("body") or {}).get("error") if isinstance(r.get("body"), dict) else None})
                    log(f"c{cycle} {n}", {x["side"]: x["status"] for x in results if x["cycle"] == cycle and x["case"] == n})
            finally:
                for name in PG_CONTAINERS.values():
                    docker("unpause", name)
            time.sleep(35)
            for n, nolog, hdr in cases:
                for s in order:
                    r = call(sides[s].base_url, keys[s][n], "/v1/chat/completions", chat_body(f"{n}c{cycle}rec", nolog), hdr, False)
                    results.append({"cycle": cycle, "order": order, "case": n + "_recovered", "side": s, "status": r["status"]})
            log(f"c{cycle} recovered", [(x["case"], x["side"], x["status"]) for x in results if x["cycle"] == cycle and x["case"].endswith("_recovered")])
        (out / "pgpause.json").write_text(json.dumps(results, default=str, indent=1))
    finally:
        for name in PG_CONTAINERS.values():
            docker("unpause", name, check=False)
        for so in sides.values():
            so.stop()
        stop.set()
        log("stopped", "pgpause")


main()
