import json
import ssl
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qsl, urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import NameOID

from litellm.proxy.agent_discovery.contracts import DiscoverySource

_SOURCE: Final = DiscoverySource(
    provider="aws_agentcore", name="prod", credential_name="qa", account="123456789012", region="us-east-1"
)


Reply = tuple[int, Mapping[str, str], bytes] | Literal["stall", "drop"]


Respond = Callable[[str, str], Reply]


def _certificate(directory: Path) -> tuple[Path, Path]:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "fake cloud")])
    hosts: Final = (
        "login.microsoftonline.com",
        "finance.services.ai.azure.com",
        "oauth2.googleapis.com",
        "cloudresourcemanager.googleapis.com",
        "us-central1-aiplatform.googleapis.com",
    )
    now: Final = datetime.now(timezone.utc)
    certificate: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(host) for host in hosts]), critical=False)
        .sign(key, hashes.SHA256())
    )
    public: Final = directory / "cloud.pem"
    private: Final = directory / "cloud.key"
    public.write_bytes(certificate.public_bytes(Encoding.PEM))
    private.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    return public, private


@contextmanager
def fake_cloud(respond: Respond, tls: Path | None = None) -> Iterator[dict[str, str]]:
    """Serve respond(method, url) and yield the environment that sends a scan child to it.

    Without `tls` the child reaches it as an AWS endpoint. With a directory for a certificate it is an HTTPS proxy.
    """
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER) if tls else None
    certificate: Final = _certificate(tls) if tls else None
    if context and certificate:
        context.load_cert_chain(*certificate)
    closing: Final = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        host = ""

        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_CONNECT(self) -> None:
            assert context
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            self.host = "https://" + self.path.removesuffix(":443")
            self.connection = context.wrap_socket(self.connection, server_side=True)
            self.rfile = self.connection.makefile("rb")
            self.wfile = self.connection.makefile("wb", buffering=0)
            self.close_connection = False

        def answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            reply: Final = respond(self.command, self.host + self.path)
            if reply == "stall":
                closing.wait(20)
            if reply == "stall" or reply == "drop":
                self.close_connection = True
                return
            status, headers, body = reply
            self.send_response(status)
            for header, value in {**headers, "Content-Length": str(len(body))}.items():
                self.send_header(header, value)
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = answer

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.handle_error = lambda request, address: None
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url: Final = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield (
            {"HTTPS_PROXY": url, "SSL_CERT_FILE": str(certificate[0])}
            if certificate
            else {"AWS_ENDPOINT_URL": url, "AWS_ACCESS_KEY_ID": "stub", "AWS_SECRET_ACCESS_KEY": "stub"}
        )
    finally:
        closing.set()
        server.shutdown()
        server.server_close()


def aws_reply(url: str, names: tuple[str, ...]) -> Reply:
    """What AWS answers for one of the three calls of a scan of runtimes with these names, four to a page."""
    target: Final = urlsplit(url)
    ids: Final = {name: f"{name}-abcdefghij" for name in names}

    def row(name: str) -> dict[str, str]:
        return {
            "agentRuntimeId": ids[name],
            "agentRuntimeName": name,
            "agentRuntimeVersion": "1",
            "agentRuntimeArn": _SOURCE.runtime_prefix + ids[name],
        }

    if target.path == "/":
        return 200, {"Content-Type": "text/xml"}, STS
    if target.path == "/runtimes/":
        start: Final = int(dict(parse_qsl(target.query)).get("nextToken") or 0)
        more: Final = {"nextToken": str(start + 4)} if start + 4 < len(names) else {}
        rows: Final = [row(name) for name in names[start : start + 4]]
        return 200, {}, json.dumps({"agentRuntimes": rows, **more}).encode()
    name: Final = target.path.split("/")[2].removesuffix("-abcdefghij")
    return 200, {}, json.dumps(row(name)).encode()


STS: Final = (
    b'<GetCallerIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><GetCallerIdentityResult>'
    b"<Account>123456789012</Account></GetCallerIdentityResult></GetCallerIdentityResponse>"
)
