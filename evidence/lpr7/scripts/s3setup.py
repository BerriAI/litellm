"""Create (or empty) the MinIO buckets for one S3 cell; usage: s3setup.py <cell>."""
import sys
from pathlib import Path

import boto3

cell = sys.argv[1]
secret = (Path(__file__).parent / ".minio").read_text().strip()
c = boto3.client("s3", endpoint_url="http://127.0.0.1:31511", aws_access_key_id="lpr4x58679minio",
                 aws_secret_access_key=secret, region_name="us-east-1")
for side in ("base", "head"):
    b = f"lpr4x58679-{cell}-{side}"
    try:
        c.create_bucket(Bucket=b)
    except c.exceptions.BucketAlreadyOwnedByYou:
        for page in c.get_paginator("list_objects_v2").paginate(Bucket=b):
            for o in page.get("Contents", []):
                c.delete_object(Bucket=b, Key=o["Key"])
    print("bucket ready", b)
