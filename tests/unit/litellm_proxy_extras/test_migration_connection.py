from datetime import datetime, timezone
from pathlib import Path
from stat import S_IMODE
from typing import Final
from urllib.parse import urlencode

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import pkcs12
from psycopg.conninfo import conninfo_to_dict


def test_the_index_job_uses_the_configured_client_identity_only_during_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm_proxy_extras.utils import ProxyExtrasDBManager

    key: Final = ec.generate_private_key(ec.SECP256R1())
    name: Final = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "migration-user")])
    cert: Final = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(datetime(2020, 1, 1, tzinfo=timezone.utc))
        .not_valid_after(datetime(2040, 1, 1, tzinfo=timezone.utc))
        .sign(key, hashes.SHA256())
    )
    identity: Final = tmp_path / "identity.p12"
    password: Final = "test + 'passphrase"
    identity.write_bytes(
        pkcs12.serialize_key_and_certificates(
            None, key, cert, None, serialization.BestAvailableEncryption(password.encode())
        )
    )
    monkeypatch.setenv("LITELLM_MIGRATION_DIR", str(tmp_path))
    query: Final = urlencode({"sslidentity": identity.name, "sslpassword": password, "sslaccept": "strict"})
    monkeypatch.setenv("DATABASE_URL", "postgresql://proxy/db?schema=tenant")
    monkeypatch.setenv("DIRECT_URL", f"postgresql://migration-user@writer/db?{query}")

    class BuildFailure(Exception):
        def __init__(self, path: Path) -> None:
            self.path = path

    def build(url: str, schema: str, entries_report: object) -> bool:
        params: Final = conninfo_to_dict(url)
        assert schema == "tenant" and params["host"] == "writer" and params["sslmode"] == "verify-full"
        cert_file: Final = Path(params["sslcert"])
        key_file: Final = Path(params["sslkey"])
        assert x509.load_pem_x509_certificate(cert_file.read_bytes()) == cert
        loaded_key: Final = serialization.load_pem_private_key(key_file.read_bytes(), params["sslpassword"].encode())
        assert loaded_key.public_key() == key.public_key()
        assert S_IMODE(key_file.stat().st_mode) == 0o600
        assert S_IMODE(key_file.parent.stat().st_mode) == 0o700
        raise BuildFailure(key_file.parent)

    with pytest.raises(BuildFailure) as failure:
        ProxyExtrasDBManager.build_request_log_indexes(build)

    assert not failure.value.path.exists()
