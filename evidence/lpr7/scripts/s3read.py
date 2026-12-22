"""Read back every object the S3 logger stored in the local MinIO for one cell; usage: s3read.py <cell> <outdir>.

Writes <outdir>/s3-<side>.json: per object, the key, the key alias, the call type, and whether the prompt
marker or the response marker appears anywhere in the object.
"""

import json
import os
import re
import sys
from pathlib import Path

import boto3

cell, out = sys.argv[1], Path(sys.argv[2])
secret = (Path(__file__).parent / ".minio").read_text().strip()
c = boto3.client("s3", endpoint_url="http://127.0.0.1:31511", aws_access_key_id="lpr4x58679minio",
                 aws_secret_access_key=secret, region_name="us-east-1")
PROMPT = re.compile(r"PRM_[A-Za-z0-9]+_END")
RESP = re.compile(r"elp[a-z]{2,8}ip", re.I)
for side in ("base", "head"):
    bucket = f"lpr4x58679-{cell}-{side}"
    rows = []
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            body = c.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read().decode("utf-8", "replace")
            for line in body.splitlines() or [body]:
                try:
                    d = json.loads(line)
                except Exception:
                    d = {}
                items = d if isinstance(d, list) else [d]
                for it in items:
                    md = it.get("metadata") if isinstance(it, dict) else None
                    rows.append({
                        "key": obj["Key"],
                        "alias": (md or {}).get("user_api_key_alias") if isinstance(md, dict) else None,
                        "call_type": it.get("call_type") if isinstance(it, dict) else None,
                        "silent": (md or {}).get("is_silent_experiment") if isinstance(md, dict) else None,
                        "prompt_markers": sorted(set(PROMPT.findall(json.dumps(it)))),
                        "resp_marker": bool(RESP.search(json.dumps(it))),
                    })
    (out / f"s3-{side}.json").write_text(json.dumps(rows, indent=1))
    by_alias = {}
    for r in rows:
        by_alias.setdefault(r["alias"], []).append(r)
    print(side, bucket, "objects:", len(rows))
    for a in sorted(by_alias, key=str):
        rs = by_alias[a]
        print(f"  {a}: n={len(rs)} silent={[r['silent'] for r in rs]} prompt={sorted({m for r in rs for m in r['prompt_markers']})} resp={any(r['resp_marker'] for r in rs)}")
