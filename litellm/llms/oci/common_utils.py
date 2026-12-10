import base64
import hashlib
import importlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from email.utils import formatdate
from pathlib import Path
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, field_validator

from litellm._logging import verbose_logger
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.base import LiteLLMBaseModel

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    _CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    _CRYPTOGRAPHY_AVAILABLE = False

try:
    from litellm._version import version as _litellm_version
except ImportError:
    _litellm_version = "0.0.0"


# OCI GenAI REST API version — stable since service launch, unlikely to change
OCI_API_VERSION: Final = "20231130"


def _require_cryptography() -> None:
    if not _CRYPTOGRAPHY_AVAILABLE:
        raise ImportError(
            "cryptography package is required for OCI authentication. Please install it with: pip install cryptography"
        )


class OCIError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: httpx.Headers | None = None,
    ):
        super().__init__(
            status_code=status_code,
            message=message,
            headers=headers,
        )


# ---------------------------------------------------------------------------
# OCI signing protocol and helpers
# ---------------------------------------------------------------------------


class OCISignerProtocol(Protocol):
    """
    Protocol for OCI request signers (e.g., oci.signer.Signer).

    Compatible with the OCI Python SDK's Signer class.
    See: https://docs.oracle.com/en-us/iaas/tools/python/latest/api/signing.html
    """

    def do_request_sign(self, request: "OCIRequestWrapper", *, enforce_content_headers: bool = False) -> None:
        pass


@dataclass
class OCIRequestWrapper:
    """
    Wrapper for HTTP requests compatible with OCI signer interface.

    Wraps request data in the format expected by OCI SDK signers, which require
    objects with method, url, headers, body, and path_url attributes.
    """

    method: str
    url: str
    headers: dict
    body: bytes

    @property
    def path_url(self) -> str:
        """Returns the path + query string for OCI signing."""
        parsed: Final = urlparse(self.url)
        return parsed.path + ("?" + parsed.query if parsed.query else "")


def sha256_base64(data: bytes) -> str:
    # SHA-256 is used here to compute the x-content-sha256 header required by the
    # OCI HTTP signing specification (RSA-SHA256 request signing), not for password
    # or secret hashing.  This is the correct and mandated algorithm for this purpose.
    # See: https://docs.oracle.com/en-us/iaas/Content/API/Concepts/signingrequests.htm
    #
    # ``usedforsecurity=False`` declares non-security intent to static analyzers
    # (CodeQL ``py/weak-sensitive-data-hashing``) — without it the request body
    # gets flagged as "password-like data" via taint tracking.
    digest: Final = hashlib.sha256(data, usedforsecurity=False).digest()  # noqa: S324
    return base64.b64encode(digest).decode()


def build_signature_string(method: str, path: str, headers: dict, signed_headers: list) -> str:
    lines: Final = []
    for header in signed_headers:
        if header == "(request-target)":
            value = f"{method.lower()} {path}"
        else:
            value = headers[header]
        lines.append(f"{header}: {value}")
    return "\n".join(lines)


def load_private_key_from_str(key_str: str) -> "rsa.RSAPrivateKey":
    _require_cryptography()
    key: Final = serialization.load_pem_private_key(
        key_str.encode("utf-8"),
        password=None,
    )
    if not isinstance(key, rsa.RSAPrivateKey):
        raise TypeError("The provided private key is not an RSA key, which is required for OCI signing.")
    return key


def load_private_key_from_file(file_path: str) -> "rsa.RSAPrivateKey":
    """Loads a private key from a file path."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            key_str: Final = f.read().strip()
    except FileNotFoundError:
        raise FileNotFoundError(f"Private key file not found: {file_path}")
    except OSError as e:
        raise OSError(f"Failed to read private key file '{file_path}': {e}") from e

    if not key_str:
        raise ValueError(f"Private key file is empty: {file_path}")

    return load_private_key_from_str(key_str)


# ---------------------------------------------------------------------------
# Env-var credential resolution
# ---------------------------------------------------------------------------

_OCI_REGION_ENV: Final = "OCI_REGION"
_OCI_USER_ENV: Final = "OCI_USER"
_OCI_FINGERPRINT_ENV: Final = "OCI_FINGERPRINT"
_OCI_TENANCY_ENV: Final = "OCI_TENANCY"
_OCI_KEY_FILE_ENV: Final = "OCI_KEY_FILE"
_OCI_KEY_ENV: Final = "OCI_KEY"
_OCI_COMPARTMENT_ID_ENV: Final = "OCI_COMPARTMENT_ID"


def resolve_oci_credentials(optional_params: Mapping[str, object]) -> dict:
    """
    Merge OCI credentials from optional_params (explicit, always wins) and
    environment variables (fallback).

    Returns a dict with resolved values for:
        oci_region, oci_user, oci_fingerprint, oci_tenancy,
        oci_key, oci_key_file, oci_compartment_id
    """
    return {
        "oci_region": optional_params.get("oci_region") or os.environ.get(_OCI_REGION_ENV) or "us-ashburn-1",
        "oci_user": optional_params.get("oci_user") or os.environ.get(_OCI_USER_ENV),
        "oci_fingerprint": optional_params.get("oci_fingerprint") or os.environ.get(_OCI_FINGERPRINT_ENV),
        "oci_tenancy": optional_params.get("oci_tenancy") or os.environ.get(_OCI_TENANCY_ENV),
        "oci_key": optional_params.get("oci_key") or os.environ.get(_OCI_KEY_ENV),
        "oci_key_file": optional_params.get("oci_key_file") or os.environ.get(_OCI_KEY_FILE_ENV),
        "oci_compartment_id": optional_params.get("oci_compartment_id") or os.environ.get(_OCI_COMPARTMENT_ID_ENV),
    }


_OCI_REGION_PATTERN: Final = r"^[a-z][a-z0-9-]{0,30}[a-z0-9]$"
_OCI_REALM_DOMAIN_PATTERN: Final = r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$"
_OCI_REGION_RE: Final = re.compile(_OCI_REGION_PATTERN)
_OCI_ACTION_PATH_RE: Final = re.compile(rf"/{OCI_API_VERSION}/actions/[^/?#]+/?$")
_OCI_COMMERCIAL_REALM_DOMAIN: Final = "oraclecloud.com"
_OCI_INFERENCE_ENDPOINT_TEMPLATE: Final = "https://inference.generativeai.{region}.oci.{secondLevelDomain}"
_OCI_REGION_METADATA_ENV: Final = "OCI_REGION_METADATA"
_OCI_REGIONS_CONFIG_FILE: Final = "~/.oci/regions-config.json"
_OCID_REALM_RE: Final = re.compile(r"^ocid1\.[a-z0-9]+\.([a-z0-9]+)\.", re.IGNORECASE)
_OCI_REALM_DOMAINS: Final = MappingProxyType(
    {
        "oc1": "oraclecloud.com",
        "oc2": "oraclegovcloud.com",
        "oc3": "oraclegovcloud.com",
        "oc4": "oraclegovcloud.uk",
        "oc8": "oraclecloud8.com",
        "oc9": "oraclecloud9.com",
        "oc10": "oraclecloud10.com",
        "oc14": "oraclecloud14.com",
        "oc15": "oraclecloud15.com",
        "oc19": "oraclecloud.eu",
        "oc20": "oraclecloud20.com",
        "oc21": "oraclecloud21.com",
        "oc23": "oraclecloud23.com",
        "oc24": "oraclecloud24.com",
        "oc26": "oraclecloud26.com",
        "oc29": "oraclecloud29.com",
        "oc35": "oraclecloud35.com",
        "oc42": "oraclecloud42.com",
        "oc51": "oraclecloud51.com",
        "oc52": "oraclecloud52.com",
    }
)


class OCIRegionMetadata(LiteLLMBaseModel):
    """One entry of the OCI SDK's region metadata schema, as found in
    ``~/.oci/regions-config.json`` (a JSON array) or ``OCI_REGION_METADATA`` (one object).
    Values are lowercased before validation, as the SDK does."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    region_identifier: str = Field(alias="regionIdentifier", pattern=_OCI_REGION_PATTERN)
    realm_domain_component: str = Field(alias="realmDomainComponent", pattern=_OCI_REALM_DOMAIN_PATTERN)

    @field_validator("region_identifier", "realm_domain_component", mode="before")
    @classmethod
    def _lowercase(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value


_JSON_ARRAY: Final = TypeAdapter(tuple[JsonValue, ...])


def _validated_region_metadata(raw: JsonValue, source: str) -> OCIRegionMetadata | None:
    try:
        return OCIRegionMetadata.model_validate(raw)
    except ValidationError as e:
        verbose_logger.warning("Ignoring OCI region metadata entry in %s: %s", source, e)
        return None


def _region_metadata_from_file() -> tuple[OCIRegionMetadata, ...]:
    path: Final = Path(os.path.expanduser(_OCI_REGIONS_CONFIG_FILE))
    if not path.is_file():
        return ()
    try:
        raw_entries: Final = _JSON_ARRAY.validate_json(path.read_bytes())
    except (OSError, ValidationError) as e:
        verbose_logger.warning("Ignoring OCI region metadata in %s: %s", path, e)
        return ()
    candidates: Final = (_validated_region_metadata(raw, str(path)) for raw in raw_entries)
    return tuple(entry for entry in candidates if entry is not None)


def _region_metadata_from_env() -> tuple[OCIRegionMetadata, ...]:
    raw: Final = os.environ.get(_OCI_REGION_METADATA_ENV)
    if not raw:
        return ()
    try:
        return (OCIRegionMetadata.model_validate_json(raw),)
    except ValidationError as e:
        verbose_logger.warning("Ignoring OCI region metadata in %s: %s", _OCI_REGION_METADATA_ENV, e)
        return ()


def _realm_domain_from_ocid(ocid: str | None) -> str | None:
    match: Final = _OCID_REALM_RE.match(ocid) if ocid else None
    return _OCI_REALM_DOMAINS.get(match.group(1).lower()) if match else None


def _realm_domain_from_metadata(region: str) -> str | None:
    entries: Final = (*_region_metadata_from_file(), *_region_metadata_from_env())
    return next((entry.realm_domain_component for entry in entries if entry.region_identifier == region), None)


@runtime_checkable
class _OCIRegionRegistry(Protocol):
    def endpoint_for(self, service: str, region: str, service_endpoint_template: str) -> str: ...


def _load_oci_region_registry() -> _OCIRegionRegistry | None:
    try:
        registry: Final = importlib.import_module("oci.regions")
    except ImportError:
        return None
    return registry if isinstance(registry, _OCIRegionRegistry) else None


def resolve_oci_inference_endpoint(region: str, compartment_id: str | None = None) -> str:
    """Return the GenAI inference endpoint for ``region`` in whichever OCI realm hosts it.

    The realm's second-level domain comes first from the realm key inside ``compartment_id``
    (``ocid1.compartment.oc2..`` is the Government realm), then from the OCI SDK's region
    registry when the SDK is installed, then from the per-region metadata sources the SDK
    reads, ``~/.oci/regions-config.json`` and ``OCI_REGION_METADATA``, and otherwise defaults
    to the commercial realm. Realm domains per ``oci/regions_definitions.py`` in oci 2.187.0.
    A region that is not described anywhere therefore keeps its commercial endpoint, so one
    government deployment never redirects the others.
    """
    realm_domain: Final = _realm_domain_from_ocid(compartment_id)
    if realm_domain is not None:
        return _OCI_INFERENCE_ENDPOINT_TEMPLATE.format(region=region, secondLevelDomain=realm_domain)
    registry: Final = _load_oci_region_registry()
    if registry is not None:
        return registry.endpoint_for(
            "generative_ai_inference", region=region, service_endpoint_template=_OCI_INFERENCE_ENDPOINT_TEMPLATE
        )
    return _OCI_INFERENCE_ENDPOINT_TEMPLATE.format(
        region=region, secondLevelDomain=_realm_domain_from_metadata(region) or _OCI_COMMERCIAL_REALM_DOMAIN
    )


def get_oci_base_url(optional_params: Mapping[str, object], api_base: str | None = None) -> str:
    """Return the OCI inference base URL, respecting any explicit api_base override.

    If ``api_base`` already ends with a fully-formed OCI action path
    (``/{OCI_API_VERSION}/actions/<name>``), that suffix is stripped so callers
    can append their own action path without producing a doubled URL.
    """
    if api_base:
        return _OCI_ACTION_PATH_RE.sub("", api_base).rstrip("/")
    creds: Final = resolve_oci_credentials(optional_params)
    region: Final = creds["oci_region"]
    if not isinstance(region, str) or not _OCI_REGION_RE.match(region):
        raise OCIError(
            status_code=400,
            message=(
                f"Invalid OCI region {region!r}: must match ^[a-z][a-z0-9-]{{0,30}}[a-z0-9]$ (e.g. 'us-ashburn-1')."
            ),
        )
    compartment_id: Final = creds["oci_compartment_id"]
    return resolve_oci_inference_endpoint(region, compartment_id if isinstance(compartment_id, str) else None)


# ---------------------------------------------------------------------------
# Signing implementations (shared by chat, embed, and rerank configs)
# ---------------------------------------------------------------------------


def sign_with_oci_signer(
    headers: dict,
    optional_params: dict,
    request_data: dict,
    api_base: str,
) -> tuple[dict, bytes]:
    """Sign a request using an OCI SDK Signer object passed in optional_params."""
    oci_signer: Final = optional_params.get("oci_signer")
    body: Final = json.dumps(request_data).encode("utf-8")
    method: Final = str(optional_params.get("method", "POST")).upper()

    if method not in {"POST", "GET", "PUT", "DELETE", "PATCH"}:
        raise ValueError(f"Unsupported HTTP method: {method}")

    prepared_headers: Final = {**headers}
    prepared_headers.setdefault("content-type", "application/json")
    prepared_headers.setdefault("content-length", str(len(body)))

    request_wrapper: Final = OCIRequestWrapper(method=method, url=api_base, headers=prepared_headers, body=body)

    if oci_signer is None:
        raise ValueError("oci_signer cannot be None when calling sign_with_oci_signer")

    try:
        oci_signer.do_request_sign(request_wrapper, enforce_content_headers=True)
    except Exception as e:
        raise OCIError(
            status_code=500,
            message=(
                f"Failed to sign request with provided oci_signer: {e}. "
                "The signer must implement the OCI SDK Signer interface with a "
                "do_request_sign(request, enforce_content_headers=True) method. "
                "See: https://docs.oracle.com/en-us/iaas/tools/python/latest/api/signing.html"
            ),
        ) from e

    headers.update(request_wrapper.headers)
    return headers, body


def sign_with_manual_credentials(
    headers: dict,
    optional_params: dict,
    request_data: dict,
    api_base: str,
) -> tuple[dict, bytes]:
    """Sign a request using manually provided OCI credentials (user/fingerprint/tenancy/key)."""
    creds: Final = resolve_oci_credentials(optional_params)
    oci_user: Final = creds["oci_user"]
    oci_fingerprint: Final = creds["oci_fingerprint"]
    oci_tenancy: Final = creds["oci_tenancy"]
    oci_key: Final = creds["oci_key"]
    oci_key_file: Final = creds["oci_key_file"]

    if not oci_user or not oci_fingerprint or not oci_tenancy or not (oci_key or oci_key_file):
        raise OCIError(
            status_code=401,
            message=(
                "Missing required OCI credentials: oci_user, oci_fingerprint, oci_tenancy, "
                "and at least one of oci_key or oci_key_file. "
                "These can also be supplied via environment variables: "
                f"{_OCI_USER_ENV}, {_OCI_FINGERPRINT_ENV}, {_OCI_TENANCY_ENV}, {_OCI_KEY_ENV} (or {_OCI_KEY_FILE_ENV}). "
                "Alternatively, provide an oci_signer object from the OCI SDK."
            ),
        )

    method: Final = str(optional_params.get("method", "POST")).upper()
    body: Final = json.dumps(request_data).encode("utf-8")
    parsed: Final = urlparse(api_base)
    path: Final = parsed.path or "/"
    host: Final = parsed.netloc

    date: Final = formatdate(usegmt=True)
    content_type: Final = headers.get("content-type", "application/json")
    content_length: Final = str(len(body))
    x_content_sha256: Final = sha256_base64(body)

    headers_to_sign: Final[dict[str, str]] = {
        "date": date,
        "host": host,
        "content-type": content_type,
        "content-length": content_length,
        "x-content-sha256": x_content_sha256,
    }

    signed_header_names: Final = [
        "date",
        "(request-target)",
        "host",
        "content-length",
        "content-type",
        "x-content-sha256",
    ]
    signing_string: Final = build_signature_string(method, path, headers_to_sign, signed_header_names)

    _require_cryptography()

    # Resolve the private key — prefer inline PEM content over file path
    oci_key_content: str | None = None
    if oci_key:
        if not isinstance(oci_key, str):
            raise OCIError(
                status_code=400,
                message=(
                    f"oci_key must be a string containing the PEM private key content. "
                    f"Got type: {type(oci_key).__name__}"
                ),
            )
        oci_key_content = oci_key.replace("\\n", "\n").replace("\r\n", "\n")

    private_key: Final = (
        load_private_key_from_str(oci_key_content)
        if oci_key_content
        else load_private_key_from_file(oci_key_file)
        if oci_key_file
        else None
    )

    if private_key is None:
        raise OCIError(
            status_code=400,
            message="Private key is required for OCI authentication. Provide either oci_key or oci_key_file.",
        )

    signature: Final = private_key.sign(
        signing_string.encode("utf-8"),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    signature_b64: Final = base64.b64encode(signature).decode()

    key_id: Final = f"{oci_tenancy}/{oci_user}/{oci_fingerprint}"
    authorization: Final = (
        'Signature version="1",'
        f'keyId="{key_id}",'
        'algorithm="rsa-sha256",'
        f'headers="{" ".join(signed_header_names)}",'
        f'signature="{signature_b64}"'
    )

    headers.update(
        {
            "authorization": authorization,
            "date": date,
            "host": host,
            "content-type": content_type,
            "content-length": content_length,
            "x-content-sha256": x_content_sha256,
        }
    )
    return headers, body


def sign_oci_request(
    headers: dict,
    optional_params: dict,
    request_data: dict,
    api_base: str,
    api_key: str | None = None,
    model: str | None = None,
    stream: bool | None = None,
    fake_stream: bool | None = None,
) -> tuple[dict, bytes]:
    """
    Route to the appropriate OCI signing method based on what credentials are present.

    If ``oci_signer`` is in optional_params, use the OCI SDK signer object.
    Otherwise use manual RSA-SHA256 signing with explicit credentials (which can
    also be supplied via OCI_* environment variables).

    Returns:
        Tuple of (signed_headers, signed_body_bytes)
    """
    if optional_params.get("oci_signer") is not None:
        return sign_with_oci_signer(headers, optional_params, request_data, api_base)
    return sign_with_manual_credentials(headers, optional_params, request_data, api_base)


def validate_oci_environment(
    headers: dict,
    optional_params: dict,
    api_key: str | None = None,
) -> dict:
    """
    Populate common OCI request headers (content-type, user-agent).

    Full credential validation is deferred to signing time so that credentials
    supplied via environment variables are resolved at call time rather than
    at construction time.
    """
    headers.setdefault("content-type", "application/json")
    headers.setdefault("user-agent", f"litellm/{_litellm_version}")
    return headers


# ---------------------------------------------------------------------------
# JSON schema utilities for OCI tool definitions
#
# OCI Generative AI does not support JSON Schema extensions ($ref, $defs,
# anyOf).  Pydantic v2 emits all three for models with Optional fields or
# nested schemas.  The helpers below are ported from the official
# langchain-oracle reference implementation so that tool schemas are always
# valid before they reach the OCI endpoint.
# ---------------------------------------------------------------------------

# Mapping from JSON Schema type names to Python type names, as expected by
# the OCI Cohere API's CohereParameterDefinition.type field.
OCI_JSON_TO_PYTHON_TYPES: Final[dict[str, str]] = {
    "string": "str",
    "number": "float",
    "boolean": "bool",
    "integer": "int",
    "array": "List",
    "object": "Dict",
    "any": "any",
}


def resolve_oci_schema_refs(schema: JsonValue) -> JsonValue:
    """Inline all ``$ref``/``$defs`` references — OCI does not support JSON Schema ``$ref``."""
    raw_defs: Final = schema.get("$defs") if isinstance(schema, dict) else None
    defs: Final[dict[str, JsonValue]] = raw_defs if isinstance(raw_defs, dict) else {}
    resolving_stack: Final[set[str]] = set()

    def _resolve(obj: JsonValue) -> JsonValue:
        if isinstance(obj, dict):
            ref: Final = obj.get("$ref")
            if ref is not None:
                if isinstance(ref, str) and ref.startswith("#/$defs/"):
                    key: Final = ref.split("/")[-1]
                    if key in resolving_stack:
                        return {"type": "object"}  # break cycles
                    resolving_stack.add(key)
                    try:
                        return _resolve(defs.get(key, obj))
                    finally:
                        resolving_stack.discard(key)
                return obj  # external $ref — leave unchanged
            return {k: _resolve(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_resolve(item) for item in obj]
        return obj

    resolved: Final = _resolve(schema)
    if isinstance(resolved, dict):
        resolved.pop("$defs", None)
    return resolved


def resolve_oci_schema_anyof(obj: JsonValue) -> JsonValue:
    """Resolve Pydantic v2 ``Optional[T]`` → ``anyOf`` patterns.

    Pydantic v2 emits ``{"anyOf": [{"type": "T"}, {"type": "null"}]}`` for
    ``Optional[T]``.  OCI models don't understand ``anyOf``, so we pick the
    first non-null branch and merge top-level metadata into it.
    """
    if isinstance(obj, dict):
        raw_any_of: Final = obj.get("anyOf")
        if raw_any_of is not None and "type" not in obj:
            branches: Final = raw_any_of if isinstance(raw_any_of, list) else []
            non_null: Final = [t for t in branches if not (isinstance(t, dict) and t.get("type") == "null")]
            if non_null:
                first: Final = non_null[0]
                resolved: Final[dict[str, JsonValue]] = {**obj, **first} if isinstance(first, dict) else {**obj}
                resolved.pop("anyOf", None)
                return resolve_oci_schema_anyof(resolved)
        return {k: resolve_oci_schema_anyof(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_oci_schema_anyof(item) for item in obj]
    return obj


_NAMED_SCHEMA_KEYWORDS: Final = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
)
_DATA_KEYWORDS: Final = frozenset({"default", "const", "enum", "examples", "example", "dependentRequired"})


def sanitize_oci_schema(schema: JsonValue) -> JsonValue:
    """Recursively remove OCI-incompatible fields from a JSON schema.

    Strips ``title`` annotations, leaving property names and data values alone,
    removes ``None``-valued ``default`` entries, normalises ``type: [T, "null"]``
    list types, and ensures arrays carry an ``items`` definition.
    """
    if isinstance(schema, list):
        return [sanitize_oci_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    sanitized: Final[dict[str, JsonValue]] = {}
    for key, value in schema.items():
        if key in _NAMED_SCHEMA_KEYWORDS and isinstance(value, dict):
            sanitized[key] = {name: sanitize_oci_schema(sub_schema) for name, sub_schema in value.items()}
            continue
        if key in _DATA_KEYWORDS and value is not None:
            sanitized[key] = value
            continue
        if key == "title":
            continue
        if key == "default" and value is None:
            continue
        if key == "type":
            if value == "any":
                sanitized[key] = "object"
                continue
            if isinstance(value, list):
                non_null = [t for t in value if t != "null"]
                sanitized[key] = non_null[0] if non_null else "string"
                continue
        sanitized[key] = sanitize_oci_schema(value)

    if sanitized.get("type") == "array" and "items" not in sanitized:
        sanitized["items"] = {"type": "object"}

    required: Final = sanitized.get("required")
    properties: Final = sanitized.get("properties")
    if "required" in sanitized:
        if isinstance(required, list) and isinstance(properties, dict):
            sanitized["required"] = [f for f in required if isinstance(f, str) and f in properties]
        elif not isinstance(required, list):
            sanitized["required"] = []

    return sanitized


def enrich_cohere_param_description(description: str, param_schema: dict[str, JsonValue]) -> str:
    """Embed schema constraints into a Cohere parameter description.

    ``CohereParameterDefinition`` only has ``type``, ``description``, and
    ``isRequired``.  Rich constraints (``enum``, ``format``, ``minimum``,
    ``maximum``, ``pattern``) are appended to the description string so the
    model can still see and respect them.
    """
    parts: Final = [description] if description else []
    if "enum" in param_schema:
        parts.append(f"Allowed values: {param_schema['enum']}")
    if "format" in param_schema:
        parts.append(f"Format: {param_schema['format']}")
    if "minimum" in param_schema or "maximum" in param_schema:
        range_parts: Final = []
        if "minimum" in param_schema:
            range_parts.append(f"min={param_schema['minimum']}")
        if "maximum" in param_schema:
            range_parts.append(f"max={param_schema['maximum']}")
        parts.append(f"Range: {', '.join(range_parts)}")
    if "pattern" in param_schema:
        parts.append(f"Pattern: {param_schema['pattern']}")
    nested_schema: Final = _nested_schema_note(param_schema)
    if nested_schema:
        parts.append(nested_schema)
    return ". ".join(parts) if parts else ""


def _nested_schema_note(param_schema: Mapping[str, JsonValue]) -> str:
    items: Final = param_schema.get("items")
    if isinstance(items, dict) and set(items) - {"type"}:
        return f"Item schema: {json.dumps(items, separators=(',', ':'), ensure_ascii=False)}"
    if "properties" in param_schema:
        fields: Final = {key: param_schema[key] for key in ("properties", "required") if key in param_schema}
        return f"Fields: {json.dumps(fields, separators=(',', ':'), ensure_ascii=False)}"
    return ""
