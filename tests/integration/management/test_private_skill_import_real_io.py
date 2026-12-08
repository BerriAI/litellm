import datetime
import hmac
import io
import ipaddress
import ssl
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from pydantic import SecretStr

import litellm
from litellm.proxy.discovery_endpoints.skill_import import (
    SkillImportError,
    fetch_skill_source,
    parse_skill_source,
    select_imported_skill,
)

TOKEN: Final = "gitlab_pat_UnitSecretValue12"
MANIFEST: Final = b"---\nname: pdf-summarizer\ndescription: Summarize PDFs.\n---\n\nRead the PDF.\n"


def _certificate() -> tuple[bytes, bytes]:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name: Final = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now: Final = datetime.datetime.now(datetime.timezone.utc)
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    return (
        cert.public_bytes(serialization.Encoding.PEM),
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
    )


def _zip() -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("repo/SKILL.md", MANIFEST)
    return buffer.getvalue()


class _ArchiveServer(ThreadingHTTPServer):
    archive: bytes
    seen_paths: list[str]
    seen_tokens: list[str]


def _handler(archive: bytes, seen_paths: list[str], seen_tokens: list[str]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            supplied: Final = self.headers.get("PRIVATE-TOKEN") or ""
            seen_paths.append(self.path.split("?", 1)[0])
            seen_tokens.append(supplied)
            accepted: Final = len(supplied) == len(TOKEN) and hmac.compare_digest(supplied, TOKEN)
            if self.path.split("?", 1)[0] != "/api/v4/projects/acme%2Fskills/repository/archive.zip" or not accepted:
                body: Final = f"rejected {supplied}".encode()
                self.send_response(401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(archive)))
            self.end_headers()
            self.wfile.write(archive)

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


@pytest.mark.asyncio
async def test_private_gitlab_stub_accepts_only_the_token(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    cert, key = _certificate()
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(cert)
    key_path.write_bytes(key)
    paths: list[str] = []
    tokens: list[str] = []
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _handler(_zip(), paths, tokens))
    context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    port: Final = server.server_address[1]
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{port}"])
    thread.start()
    try:
        source: Final = parse_skill_source(
            f"https://127.0.0.1:{port}/acme/skills",
            skill="pdf-summarizer",
            ref="HEAD",
            path=None,
            has_token=True,
        )
        assert not isinstance(source, SkillImportError)
        async with httpx.AsyncClient(verify=False, trust_env=False, timeout=10) as client:
            rejected: Final = await fetch_skill_source(source, client, SecretStr("wrong-token-value"))
            assert isinstance(rejected, SkillImportError) and rejected.status == 401
            assert TOKEN not in rejected.message and "wrong-token-value" not in rejected.message
            imported: Final = await fetch_skill_source(source, client, SecretStr(TOKEN))
        assert isinstance(imported, bytes)
        selected: Final = select_imported_skill(imported, source)
        assert not isinstance(selected, SkillImportError)
        assert selected.declared_name == "pdf-summarizer"
        assert paths == ["/api/v4/projects/acme%2Fskills/repository/archive.zip"] * 2
        assert TOKEN not in paths[0]
        assert tokens == ["wrong-token-value", TOKEN]
    finally:
        server.shutdown()
        server.server_close()
