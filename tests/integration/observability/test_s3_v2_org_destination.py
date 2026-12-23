import json
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from _s3_v2_support import BUCKET, s3_config, surface_reply
from integration._support.client import Gateway, JsonValue, eventually, object_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

ORG_A_BUCKET: Final = "org-a-bucket"
ORG_B_BUCKET: Final = "org-b-bucket"


@dataclass(slots=True)
class MultiBucketS3Sink:
    """Records accepted S3 PUT payloads keyed by their bucket, for a proxy that logs different
    requests to different buckets. Accepts any bucket under the shared prefix, so one sink can stand
    in for a per-organization destination and the proxy-wide default at once."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    by_bucket: dict[str, list[dict[str, JsonValue]]] = field(default_factory=dict)  # mutable-ok: appended under lock per PUT

    def respond(self, request: Request) -> Reply:
        if request.method != "PUT":
            return Reply(status=404)
        bucket: Final = request.target.lstrip("/").split("/", 1)[0]
        payloads: Final = tuple(object_value(json.loads(line)) for line in request.body.splitlines() if line.strip())
        with self.lock:
            self.by_bucket.setdefault(bucket, []).extend(payloads)
        return Reply()

    def ids_in(self, bucket: str) -> frozenset[str]:
        with self.lock:
            return frozenset(str(payload["id"]) for payload in self.by_bucket.get(bucket, ()))

    def total(self) -> int:
        with self.lock:
            return sum(len(payloads) for payloads in self.by_bucket.values())


def _org_s3_logging(bucket: str) -> Mapping[str, JsonValue]:
    return {
        "logging": [
            {
                "callback_name": "s3_v2",
                "callback_type": "success",
                "callback_vars": {"s3_bucket_name": bucket, "s3_region_name": "us-east-1"},
            }
        ]
    }


def _chat(candidate: Gateway, model: str, key: str, marker: str) -> str:
    response: Final = candidate.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": marker}], "cache": {"no-cache": True}},
        key=key,
    )
    assert response.status_code == 200, response.text
    return str(response.json()["id"])


def test_org_s3_logging_routes_each_org_to_its_own_bucket(gateway: Gateway, tmp_path: Path) -> None:
    """Each organization's request logs land only in that organization's S3 bucket, while a key in no
    organization keeps logging to the proxy-wide default bucket. On the merge base the per-org
    destination is ignored and every request logs to the default bucket, so the per-org buckets are
    empty there and these assertions fail."""
    marker: Final = "orgs3" + uuid.uuid4().hex[:8]
    sink: Final = MultiBucketS3Sink()
    with wire_server(surface_reply) as provider, wire_server(sink.respond) as store:
        config: Final = s3_config(tmp_path, store.url, {})
        with (
            owned_proxy(gateway, tmp_path, {"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "3"}, config=config) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            org_a: Final = scenario.organization(models=[model], metadata=_org_s3_logging(ORG_A_BUCKET))
            org_b: Final = scenario.organization(models=[model], metadata=_org_s3_logging(ORG_B_BUCKET))
            key_a: Final = scenario.key(organization_id=org_a, models=[model])
            key_b: Final = scenario.key(organization_id=org_b, models=[model])
            key_none: Final = scenario.key(models=[model])
            id_a: Final = _chat(candidate, model, key_a, f"{marker}-a")
            id_b: Final = _chat(candidate, model, key_b, f"{marker}-b")
            id_none: Final = _chat(candidate, model, key_none, f"{marker}-none")
            eventually(sink.total, lambda total: total >= 3, seconds=60)
    assert sink.ids_in(ORG_A_BUCKET) == {id_a}, sink.ids_in(ORG_A_BUCKET)
    assert sink.ids_in(ORG_B_BUCKET) == {id_b}, sink.ids_in(ORG_B_BUCKET)
    assert sink.ids_in(BUCKET) == {id_none}, sink.ids_in(BUCKET)
