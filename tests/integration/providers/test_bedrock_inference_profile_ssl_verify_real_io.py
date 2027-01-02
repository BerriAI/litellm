import asyncio
import ipaddress
import json
import ssl
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final
from urllib.parse import quote

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.bedrock.application_inference_profile import (
    aclaude_model_behind_profile,
    claude_model_behind_profile,
)

HAIKU_5_5: Final = "anthropic.claude-haiku-5-5"
PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a5md7k8bk571"
PROFILE_ANSWER: Final = {
    "inferenceProfileName": "haiku",
    "inferenceProfileArn": PROFILE_ARN,
    "models": [
        {"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{HAIKU_5_5}"}
        for region in ("us-east-1", "us-east-2", "us-west-2")
    ],
    "inferenceProfileId": "a5md7k8bk571",
    "status": "ACTIVE",
    "type": "APPLICATION",
}
STATIC_KEYS: Final = {"aws_access_key_id": "TESTACCESSKEYID", "aws_secret_access_key": "test-secret"}


@dataclass(frozen=True, slots=True)
class _InlinePool:
    def submit(self, lookup: Callable[[], None], /) -> None:
        lookup()


@dataclass(frozen=True, slots=True)
class _PrivateControlPlane:
    endpoint: str
    ca: str


def _write_private_ca_chain(directory: Path) -> tuple[Path, Path, Path]:
    now: Final = datetime.now(timezone.utc)
    ca_key: Final = ec.generate_private_key(ec.SECP256R1())
    ca_name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "bedrock control plane test CA")])
    ca: Final = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    leaf_key: Final = ec.generate_private_key(ec.SECP256R1())
    leaf: Final = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
        .issuer_name(ca_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    paths: Final = (directory / "ca.pem", directory / "leaf.pem", directory / "leaf.key")
    paths[0].write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    paths[1].write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    paths[2].write_bytes(
        leaf_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return paths


class _ProfileAnswer(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        found: Final = self.path.partition("?")[0] == f"/inference-profiles/{quote(PROFILE_ARN, safe='')}"
        body: Final = json.dumps(PROFILE_ANSWER if found else {}).encode()
        self.send_response(200 if found else 404)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def control_plane_behind_a_private_ca(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_PrivateControlPlane]:
    ca, leaf, leaf_key = _write_private_ca_chain(tmp_path_factory.mktemp("bedrock_control_plane"))
    tls: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(leaf, leaf_key)
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _ProfileAnswer)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    serving: Final = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    yield _PrivateControlPlane(endpoint=f"https://127.0.0.1:{server.server_address[1]}", ca=str(ca))
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_deployments_ssl_verify_decides_whether_the_lookup_trusts_its_control_plane(
    control_plane_behind_a_private_ca: _PrivateControlPlane, asynchronous: bool
) -> None:
    def looked_up(ssl_settings: Mapping[str, object]) -> str | None:
        aws_params: Final = {
            **STATIC_KEYS,
            "aws_bedrock_control_plane_endpoint": control_plane_behind_a_private_ca.endpoint,
            **ssl_settings,
        }
        caches: Final = {"lookups": InMemoryCache(), "found_models": InMemoryCache(), "lookup_pool": _InlinePool()}
        if asynchronous:
            return asyncio.run(aclaude_model_behind_profile(PROFILE_ARN, aws_params, **caches))
        return claude_model_behind_profile(PROFILE_ARN, aws_params, **caches)

    assert (
        looked_up({}),
        looked_up({"ssl_verify": control_plane_behind_a_private_ca.ca}),
        looked_up({"ssl_verify": False}),
    ) == (None, HAIKU_5_5, HAIKU_5_5)
