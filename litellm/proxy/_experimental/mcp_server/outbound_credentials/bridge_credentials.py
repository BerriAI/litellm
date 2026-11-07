"""Producer and consumer helpers for the DCR-bridge ``oauth_delegate`` envelope.

A DCR-bridge ``oauth_delegate`` client presents ONE bearer that is a litellm-signed
envelope (see :mod:`.envelope`) carrying both a litellm identity and the upstream OAuth
token. The gateway token endpoint mints it (producer) at OAuth issuance, and at the MCP
admission edge the gateway derives the envelope keys from the proxy ``master_key``, opens
it, admits the request under the recovered identity, and forwards the inner upstream token
to the upstream MCP server (consumer). This module is the pure surface for both sides; the
token-endpoint and admission wiring live in their respective call sites.
"""

import hashlib
from datetime import datetime
from functools import lru_cache
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, SecretStr

from litellm.proxy._experimental.mcp_server.outbound_credentials.envelope import (
    EnvelopeIdentity,
    EnvelopeKeys,
    EnvelopeMintError,
    OpenedEnvelope,
    OpenedRefreshEnvelope,
    RefreshCredential,
    SealedEnvelope,
    UpstreamTokenGrant,
    is_envelope,
    is_refresh_envelope,
    mint_envelope,
    mint_refresh_envelope,
    open_envelope,
    open_refresh_envelope,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import derive_key_from_salt_key
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.types.llms.base import LiteLLMBaseModel

_SIGNING_KEY_DOMAIN: Final = b"litellm-mcp-bridge:envelope-signing:"
_ENCRYPTION_KEY_DOMAIN: Final = b"litellm-mcp-bridge:envelope-encryption:"

# scrypt work factors (RFC 7914). n=2**15 with r=8/p=1 costs ~50ms and ~32MB per derivation, which
# makes offline guessing of a candidate master key memory-hard rather than a bare hash comparison.
_SCRYPT_N: Final = 2**15
_SCRYPT_R: Final = 8
_SCRYPT_P: Final = 1
# scrypt's working-set is ~128 * N * r * p bytes; cap at twice that so the maxmem ceiling scales
# with every work factor and a future p or r bump does not trip "memory limit exceeded".
_SCRYPT_MAXMEM: Final = 128 * _SCRYPT_N * _SCRYPT_R * _SCRYPT_P * 2
_DERIVED_KEY_BYTES: Final = 32


@lru_cache(maxsize=8)
def envelope_keys_from_master_key(master_key: str) -> EnvelopeKeys:
    """Derive the envelope signing and encryption keys from the proxy master key.

    A memory-hard scrypt KDF (RFC 7914) over two distinct domain-label salts yields two
    independent 256-bit subkeys from the one secret, so the producer (mint) and consumer
    (open) agree on keys without persisting any. scrypt is used rather than a bare hash or
    HMAC so that a captured envelope is not a cheap offline oracle for the master key: each
    candidate guess costs a full memory-hard derivation, which is what protects a deployment
    whose master key is weaker than it should be. The result is cached (the master key is
    fixed for a process), so the KDF runs once per key and adds nothing to the per-request
    admission path. The derivation is deterministic; rotating ``master_key`` invalidates
    every outstanding envelope, which is the intended behavior for a signing-key change.

    When general_settings.fips_mode is on, both keys come from :func:`derive_key_from_salt_key` with the master key as
    context instead.
    """
    if fips_mode_active():
        return EnvelopeKeys(
            signing_key=SecretStr(derive_key_from_salt_key(_SIGNING_KEY_DOMAIN, master_key.encode())),
            encryption_key=SecretStr(derive_key_from_salt_key(_ENCRYPTION_KEY_DOMAIN, master_key.encode())),
        )
    signing: Final = hashlib.scrypt(
        master_key.encode(),
        salt=_SIGNING_KEY_DOMAIN,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_DERIVED_KEY_BYTES,
    ).hex()
    encryption: Final = hashlib.scrypt(
        master_key.encode(),
        salt=_ENCRYPTION_KEY_DOMAIN,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_DERIVED_KEY_BYTES,
    ).hex()
    return EnvelopeKeys(signing_key=SecretStr(signing), encryption_key=SecretStr(encryption))


def build_bridge_token_response(
    identity: EnvelopeIdentity,
    grant: UpstreamTokenGrant,
    keys: EnvelopeKeys,
    now: datetime,
) -> SealedEnvelope | EnvelopeMintError:
    """Seal ``grant`` for ``identity`` into the client-held bearer the token endpoint returns.

    The producer mirror of :func:`resolve_bridge_envelope`: a thin, pure wrapper over
    :func:`mint_envelope` that returns the sealed envelope, or the mint error as a value
    for the caller to map onto an OAuth error response.
    """
    return mint_envelope(identity, grant, keys, now)


def build_bridge_refresh_token_response(
    identity: EnvelopeIdentity,
    refresh: RefreshCredential,
    keys: EnvelopeKeys,
    now: datetime,
) -> SealedEnvelope | EnvelopeMintError:
    """Seal ``refresh`` for ``identity`` into the long-lived refresh envelope the token endpoint returns
    alongside the access envelope, so the client can renew without re-authenticating. A thin, pure
    wrapper over :func:`mint_refresh_envelope`; returns the mint error as a value for the caller to map.
    """
    return mint_refresh_envelope(identity, refresh, keys, now)


class BridgeRefreshOpened(LiteLLMBaseModel):
    """A valid refresh envelope presented to the token endpoint: the identity to re-validate and renew
    under, and the upstream refresh grant to exchange."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["opened"] = "opened"
    identity: EnvelopeIdentity
    refresh: RefreshCredential


class BridgeRefreshInvalid(LiteLLMBaseModel):
    """The presented refresh grant is not a valid refresh envelope for this server (not refresh-shaped,
    will not open, or minted for a different server); the token endpoint fails the refresh closed."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["invalid"] = "invalid"


BridgeRefreshResult: TypeAlias = BridgeRefreshOpened | BridgeRefreshInvalid


def open_bridge_refresh_envelope(
    refresh_value: str,
    keys: EnvelopeKeys,
    now: datetime,
    expected_server_id: str,
) -> BridgeRefreshResult:
    """Open a refresh envelope a bridge ``oauth_delegate`` client presented on a refresh_token grant.

    The token-endpoint mirror of :func:`resolve_bridge_envelope`: strips an optional ``Bearer`` scheme,
    then returns ``BridgeRefreshOpened`` with the recovered identity and upstream refresh grant, or
    ``BridgeRefreshInvalid`` for anything that is not a valid refresh envelope for this server. Never
    raises; total over hostile input via :func:`open_refresh_envelope`. ``expected_server_id`` binds the
    envelope to the server the request targets, so a refresh envelope minted for one server cannot renew
    against another. A raw upstream refresh token (not envelope-shaped) is ``BridgeRefreshInvalid``: this
    mode never hands the client a bare upstream refresh token, so it must never accept one.
    """
    candidate: Final = _strip_bearer(refresh_value)
    if not is_refresh_envelope(candidate):
        return BridgeRefreshInvalid()
    opened: Final = open_refresh_envelope(candidate, keys, now)
    if not isinstance(opened, OpenedRefreshEnvelope):
        return BridgeRefreshInvalid()
    if opened.identity.server_id != expected_server_id:
        return BridgeRefreshInvalid()
    return BridgeRefreshOpened(identity=opened.identity, refresh=opened.refresh)


class NotBridgeEnvelope(LiteLLMBaseModel):
    """The bearer is not an envelope; admission continues on its normal path."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["not_bridge_envelope"] = "not_bridge_envelope"


class BridgeEnvelopeAdmitted(LiteLLMBaseModel):
    """A valid envelope: the identity to admit under and the full upstream ``Authorization``
    value (``token_type access_token``) to forward to the upstream MCP server."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["admitted"] = "admitted"
    identity: EnvelopeIdentity
    upstream_authorization: SecretStr


class BridgeEnvelopeInvalid(LiteLLMBaseModel):
    """The bearer is envelope-shaped but did not open (expired, tampered, wrong key);
    admission must fail closed rather than fall through to normal validation."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["invalid"] = "invalid"


BridgeEnvelopeResult: TypeAlias = NotBridgeEnvelope | BridgeEnvelopeAdmitted | BridgeEnvelopeInvalid


def _strip_bearer(value: str) -> str:
    parts: Final = value.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return value


def is_bridge_envelope_shaped(authorization_value: str) -> bool:
    """Cheap, keyless test that an ``Authorization`` value carries an envelope of either kind (optional
    ``Bearer`` scheme stripped). The admission edge engages the bridge arm for an access envelope (to
    admit) and for a refresh envelope (to reject it explicitly, since a refresh credential is never
    usable at the tool-call edge); a plain upstream bearer falls through to normal oauth2 admission."""
    candidate: Final = _strip_bearer(authorization_value)
    return is_envelope(candidate) or is_refresh_envelope(candidate)


def resolve_bridge_envelope(
    authorization_value: str,
    keys: EnvelopeKeys,
    now: datetime,
    expected_server_id: str,
) -> BridgeEnvelopeResult:
    """Classify an ``Authorization`` value presented to a bridge ``oauth_delegate`` server.

    Strips an optional ``Bearer`` scheme, then returns ``NotBridgeEnvelope`` for a
    non-envelope bearer (normal admission continues), ``BridgeEnvelopeAdmitted`` with the
    recovered identity and the upstream ``Authorization`` value to forward for a valid
    envelope, and ``BridgeEnvelopeInvalid`` for an envelope-shaped bearer that will not
    open. Never raises: it is total over hostile input via :func:`open_envelope`.

    A refresh envelope is ``BridgeEnvelopeInvalid`` here: it is a valid gateway credential but only ever
    presented back to the token endpoint, never usable to authenticate a tool call, so admission must
    fail it closed rather than let it fall through to another arm.

    ``expected_server_id`` is the ``server_id`` of the MCP server the request targets; an
    opened envelope whose sealed ``server_id`` does not match is rejected as
    ``BridgeEnvelopeInvalid``. Binding here (rather than leaving it to the caller) prevents
    replaying an envelope minted for one server against another, which would forward the
    first server's upstream credential across a server boundary. ``server_id`` is not a
    secret (the caller targets that server), so a plain equality check is sufficient and,
    unlike ``hmac.compare_digest`` on ``str``, does not raise on a non-ASCII server_id.
    """
    candidate: Final = _strip_bearer(authorization_value)
    if is_refresh_envelope(candidate):
        return BridgeEnvelopeInvalid()
    if not is_envelope(candidate):
        return NotBridgeEnvelope()
    opened: Final = open_envelope(candidate, keys, now)
    if not isinstance(opened, OpenedEnvelope):
        return BridgeEnvelopeInvalid()
    if opened.identity.server_id != expected_server_id:
        return BridgeEnvelopeInvalid()
    grant: Final = opened.grant
    authorization_scheme: Final = "Bearer" if grant.token_type.lower() == "bearer" else grant.token_type
    upstream_authorization: Final = f"{authorization_scheme} {grant.access_token.get_secret_value()}"
    return BridgeEnvelopeAdmitted(identity=opened.identity, upstream_authorization=SecretStr(upstream_authorization))
