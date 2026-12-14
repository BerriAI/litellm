import logging
import os
import time
from urllib.parse import quote, urlsplit

from e2e_http import AuthHeaders, NoBody, UnauthorizedError, get_external, post_external, unwrap_status
from pydantic import BaseModel


class Definition(BaseModel):
    provider: str
    enabled: bool


class Source(BaseModel):
    definition: Definition
    active_scan: str | None
    last_error: str | None


class Run(BaseModel):
    id: str
    status: str
    error: str | None


class Runs(BaseModel):
    data: list[Run]


class Queued(BaseModel):
    queued: str


class Resource(BaseModel):
    source: str
    scan: str
    external_id: str


class Resources(BaseModel):
    generation: str
    data: list[Resource]


def verify(base: str, auth: AuthHeaders, provider: str, source: str, expected_id: str) -> None:
    path = f"{base}/sources/{quote(source, safe='')}"

    def read() -> Source:
        return unwrap_status(get_external(path, headers=auth, response_type=Source, timeout=10), 200)

    def runs() -> list[Run]:
        return unwrap_status(get_external(path + "/runs", headers=auth, response_type=Runs, timeout=10), 200).data

    before = read()
    assert before.definition.provider == provider and before.definition.enabled
    previous = {run.id for run in runs()}
    result = post_external(path + "/sync", headers=auth, json=NoBody(), response_type=Queued, timeout=10)
    assert unwrap_status(result, 202).queued == source
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        current = read()
        if current.active_scan and current.active_scan != before.active_scan:
            break
        if current.last_error:
            recent = runs()
            if recent and recent[0].id not in previous and recent[0].status == "failed":
                raise RuntimeError(recent[0].error)
        time.sleep(2)
    else:
        raise TimeoutError(provider + " did not publish a new scan")
    scan = current.active_scan
    assert any(run.id == scan and run.status == "complete" for run in runs())
    offset = 0
    generation = None
    while time.monotonic() < deadline:
        url = f"{base}/resources?limit=100&offset={offset}"
        if generation:
            url += "&generation=" + quote(generation, safe="")
        page = unwrap_status(get_external(url, headers=auth, response_type=Resources, timeout=10), 200)
        assert generation is None or generation == page.generation
        generation = page.generation
        rows = page.data
        offset += len(rows)
        if any(row.source == source and row.scan == scan and row.external_id == expected_id for row in rows):
            logging.getLogger(__name__).info("Verified a new generation for %s", provider)
            return
        if len(rows) < 100:
            break
    raise AssertionError(provider + " did not return the expected cloud resource")


if __name__ == "__main__":
    origin = os.environ["DISCOVERY_BASE_URL"].rstrip("/")
    url = urlsplit(origin)
    if url.scheme != "https" and (url.scheme != "http" or url.hostname != "127.0.0.1"):
        raise ValueError("use HTTPS or a loopback port forward")
    bypass = os.environ.get("no_proxy") or os.environ.get("NO_PROXY", "")
    exclusions = {item.strip() for item in bypass.split(",")}
    if url.hostname == "127.0.0.1" and not exclusions.intersection({"*", url.hostname}):
        raise ValueError("include 127.0.0.1 in NO_PROXY for local checks")
    root = origin + "/v1/discovery"
    assert isinstance(get_external(root + "/sources", response_type=NoBody, timeout=10), UnauthorizedError)
    headers = AuthHeaders(authorization="Bearer " + os.environ["DISCOVERY_ADMIN_TOKEN"])
    for platform in ("aws_agentcore", "azure_foundry", "vertex_ai"):
        prefix = platform.upper()
        verify(root, headers, platform, os.environ[prefix + "_SOURCE"], os.environ[prefix + "_EXPECTED_ID"])
