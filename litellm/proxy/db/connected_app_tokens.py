import hashlib
import json
import secrets
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from uuid import uuid4

from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.proxy.auth.connected_app_proofs import (
    InvalidProof,
    ReplayEvidence,
    verify_client_assertion,
    verify_dpop,
)
from litellm.proxy.db.connected_apps import (
    ConnectedAppMembershipDenied,
    ConnectedAppPolicyUnavailable,
    ConnectedAppRepository,
)
from litellm.proxy.mcp_server.oauth_utils import pkce_s256_challenge

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

Credential: TypeAlias = Literal["llmca_code_", "llmca_at_", "llmca_rt_"]


class InvalidGrant(ValueError):
    pass


class InvalidClient(ValueError):
    pass


def new_secret(namespace: Credential) -> str:
    return namespace + secrets.token_urlsafe(32)


def credential_digest(namespace: Credential, token: str) -> str:
    encoded: Final = token.removeprefix(namespace)
    if not token.startswith(namespace) or len(encoded) != 43:
        raise InvalidGrant("Invalid credential encoding")
    if (
        not encoded.isascii()
        or any(not (char.isalnum() or char in "-_") for char in encoded)
        or encoded[-1] not in "AEIMQUYcgkosw048"
    ):
        raise InvalidGrant("Invalid credential encoding")
    return hashlib.sha256(b"litellm-connected-app-v1\0" + namespace.encode() + b"\0" + token.encode()).hexdigest()


async def _primary_now(tx: "PrismaTransaction") -> int:
    timing: Final = await tx.query_first(
        "SELECT floor(extract(epoch FROM pg_catalog.clock_timestamp()))::bigint AS seconds"
    )
    if timing is None or not isinstance(timing["seconds"], int):
        raise ConnectedAppPolicyUnavailable("Primary clock is unavailable")
    return timing["seconds"]


async def claim_proofs(tx: "PrismaTransaction", gateway_id: str, *proofs: ReplayEvidence) -> None:
    for proof in proofs:
        claimed = await tx.execute_raw(
            """INSERT INTO "LiteLLM_ConnectedAppReplayClaim" (gateway_id, kind, key_or_client, jti_digest, expires_at)
               VALUES ($1::text::uuid, $2, $3, decode($4, 'hex'), to_timestamp($5::bigint))
               ON CONFLICT DO NOTHING""",
            gateway_id,
            proof.kind,
            proof.namespace,
            proof.digest.hex(),
            proof.retain_until,
        )
        if claimed != 1:
            if proof.kind == "client_assertion":
                raise InvalidClient("Client assertion has already been used")
            raise InvalidProof("DPoP proof has already been used")
    primary_now: Final = await _primary_now(tx)
    for proof in proofs:
        proof.check_time(primary_now)


async def authenticate_client(
    tx: "PrismaTransaction",
    *,
    client_id: str,
    assertion: str,
    dpop: str,
    issuer: str,
    endpoint: str,
) -> Mapping[str, object]:
    # FOR SHARE serializes token writes with client disablement and key changes.
    client: Final = await tx.query_first(
        """SELECT client_id, gateway_id::text, installation_id::text, dpop_jkt, redirect_uri,
                  to_json(allowed_scopes) AS scopes, allowed_team_ids, allow_personal_context
           FROM "LiteLLM_ConnectedAppClient" WHERE client_id = $1 AND disabled_at IS NULL FOR SHARE""",
        client_id,
    )
    if client is None:
        raise InvalidClient("Connected client is unavailable")
    rows: Final = await tx.query_raw(
        """SELECT jkt, jwk::text FROM "LiteLLM_ConnectedAppClientKey"
           WHERE client_id = $1 AND (retires_at IS NULL OR retires_at > clock_timestamp())""",
        client_id,
    )
    enrolled_keys: Final = {str(row["jkt"]): json.loads(str(row["jwk"])) for row in rows}
    now: Final = await _primary_now(tx)
    try:
        client_proof: Final = verify_client_assertion(
            assertion,
            client_id=client_id,
            enrolled_keys=enrolled_keys,
            issuer=issuer,
            primary_now=now,
        )
    except InvalidProof as exc:
        raise InvalidClient("Invalid client assertion") from exc
    sender_proof: Final = verify_dpop(
        dpop,
        enrolled_jkt=str(client["dpop_jkt"]),
        method="POST",
        external_uri=endpoint,
        primary_now=now,
    )
    await claim_proofs(tx, str(client["gateway_id"]), client_proof, sender_proof)
    return client


async def read_access_identity(
    tx: "PrismaTransaction",
    *,
    access_token: str,
    dpop: str,
    method: str,
    uri: str,
) -> Mapping[str, object]:
    identity: Final = await tx.query_first(
        """SELECT c.gateway_id::text, c.installation_id::text, g.grant_id::text, g.subject_id::text, s.user_id, t.team_id,
                  g.team_incarnation_id::text, g.issuer, g.resource, g.expires_at::text, g.dpop_jkt,
                  to_json(g.scopes) AS scopes, gw.authorization_revision, gw.approved_config_digest,
                  u.user_alias AS display_name,
                  COALESCE(team.organization_id, u.organization_id) AS organization_id,
                  u.object_permission_id AS user_object_permission_id,
                  transaction_timestamp()::text AS validated_at,
                  LEAST(a.expires_at, g.expires_at, g.idle_expires_at)::text AS admission_expires_at
           FROM "LiteLLM_ConnectedAppAccessToken" a
           JOIN "LiteLLM_ConnectedAppGrant" g USING (grant_id)
           JOIN "LiteLLM_ConnectedAppSubject" s USING (subject_id)
           JOIN "LiteLLM_UserTable" u USING (user_id)
           JOIN "LiteLLM_ConnectedAppClient" c USING (client_id)
           JOIN "LiteLLM_ConnectedAppGateway" gw ON gw.instance_id = c.gateway_id
           LEFT JOIN "LiteLLM_ConnectedAppTeam" t ON t.incarnation_id = g.team_incarnation_id
           LEFT JOIN "LiteLLM_TeamTable" team ON team.team_id = t.team_id
           WHERE a.token_hash = decode($1, 'hex')
             AND a.expires_at > clock_timestamp() AND g.expires_at > clock_timestamp()
             AND g.idle_expires_at > clock_timestamp() AND g.revoked_at IS NULL
             AND c.disabled_at IS NULL AND c.dpop_jkt = g.dpop_jkt AND g.security_epoch = gw.security_epoch
             AND u.metadata->'scim_active' IS DISTINCT FROM 'false'::jsonb
             AND u.password_reset_required IS NOT TRUE
             AND CASE WHEN g.team_incarnation_id IS NULL THEN
                 c.allow_personal_context AND NOT EXISTS (
                     SELECT 1 FROM unnest(u.teams) member_id
                     LEFT JOIN "LiteLLM_TeamTable" member_team ON member_team.team_id = member_id
                     WHERE connected_app_roster_member(member_team.members_with_roles, u.user_id) IS NOT TRUE
                        OR c.allowed_team_ids = 'null'::jsonb OR c.allowed_team_ids ? member_id
                 )
             ELSE team.blocked IS FALSE AND t.team_id = ANY(u.teams)
                 AND connected_app_roster_member(team.members_with_roles, s.user_id)
                 AND (c.allowed_team_ids = 'null'::jsonb OR c.allowed_team_ids ? t.team_id) END""",
        credential_digest("llmca_at_", access_token),
    )
    if identity is None:
        raise InvalidGrant("Access grant is unavailable")
    proof: Final = verify_dpop(
        dpop,
        enrolled_jkt=str(identity["dpop_jkt"]),
        method=method,
        external_uri=uri,
        primary_now=await _primary_now(tx),
        access_token=access_token,
    )
    await claim_proofs(tx, str(identity["gateway_id"]), proof)
    return identity


async def check_access_revision(
    tx: "PrismaTransaction",
    *,
    gateway_id: str,
    authorization_revision: int,
    validated_at: str,
    admission_expires_at: str,
) -> None:
    row: Final = await tx.query_first(
        """SELECT authorization_revision = $2
                  AND now_at >= $3::text::timestamptz
                  AND now_at < LEAST($4::text::timestamptz, $3::text::timestamptz + interval '30 seconds') AS fresh
           FROM "LiteLLM_ConnectedAppGateway"
           CROSS JOIN (SELECT clock_timestamp() AS now_at) clock
           WHERE instance_id = $1::text::uuid""",
        gateway_id,
        authorization_revision,
        validated_at,
        admission_expires_at,
    )
    if row is None or row["fresh"] is not True:
        raise ConnectedAppPolicyUnavailable("Connected application authorization decision is stale")


async def revoke_grant(tx: "PrismaTransaction", client_id: str, token: str) -> None:
    updated: Final = await tx.execute_raw(
        """UPDATE "LiteLLM_ConnectedAppGrant" SET revoked_at = clock_timestamp()
           WHERE client_id = $1 AND refresh_hash = decode($2, 'hex') AND revoked_at IS NULL""",
        client_id,
        credential_digest("llmca_rt_", token),
    )
    if updated:
        await tx.query_first("SELECT connected_app_bump_revision()")


def approved_scopes(value: object) -> Sequence[str]:
    scopes: Final = as_object_list(value)
    if not scopes or any(not isinstance(scope, str) for scope in scopes):
        raise InvalidGrant("No approved scopes")
    return [str(scope) for scope in scopes]


async def _lock_grant_identity(tx: "PrismaTransaction", row: Mapping[str, object], client_id: str) -> None:
    try:
        identity: Final = await ConnectedAppRepository.lock_identity(
            tx,
            client_id,
            str(row["user_id"]),
            str(row["team_id"]) if row["team_id"] is not None else None,
        )
    except ConnectedAppMembershipDenied as exc:
        raise InvalidGrant("Authorization context is no longer available") from exc
    if (
        identity.subject_id != row["subject_id"]
        or identity.team_incarnation_id != row["team_incarnation_id"]
        or identity.security_epoch != row["security_epoch"]
    ):
        raise InvalidGrant("Authorization context is no longer available")


async def exchange_code(
    tx: "PrismaTransaction",
    *,
    client: Mapping[str, object],
    code: str,
    redirect_uri: str,
    resource: str,
    verifier: str,
    issuer: str,
) -> Mapping[str, object]:
    digest: Final = credential_digest("llmca_code_", code)
    client_id: Final = str(client["client_id"])
    record: Final = await tx.query_first(
        """SELECT c.subject_id::text, s.user_id, c.team_incarnation_id::text, t.team_id,
                  to_json(c.scopes) AS scopes, c.issuer, c.resource,
                  c.dpop_jkt, c.security_epoch, c.grant_deadline::text
           FROM "LiteLLM_ConnectedAppCode" c
           JOIN "LiteLLM_ConnectedAppSubject" s USING (subject_id)
           LEFT JOIN "LiteLLM_ConnectedAppTeam" t ON t.incarnation_id = c.team_incarnation_id
           WHERE c.code_hash = decode($1, 'hex') AND c.client_id = $2 AND c.redirect_uri = $3
             AND c.resource = $4 AND c.issuer = $5 AND c.pkce_challenge = $6 AND c.dpop_jkt = $7
             AND c.expires_at > clock_timestamp() AND c.grant_deadline > clock_timestamp()
             AND c.consumed_at IS NULL AND c.invalidated_at IS NULL""",
        digest,
        client_id,
        redirect_uri,
        resource,
        issuer,
        pkce_s256_challenge(verifier),
        client["dpop_jkt"],
    )
    if record is None:
        raise InvalidGrant("Authorization code is unavailable")
    await _lock_grant_identity(tx, record, client_id)
    return await activate_grant(
        tx, client_id=client_id, code=record, code_digest=digest, scopes=approved_scopes(record["scopes"])
    )


async def refresh_grant(
    tx: "PrismaTransaction",
    *,
    client: Mapping[str, object],
    refresh_token: str,
    resource: str,
    issuer: str,
) -> Mapping[str, object]:
    digest: Final = credential_digest("llmca_rt_", refresh_token)
    client_id: Final = str(client["client_id"])
    grant: Final = await tx.query_first(
        """SELECT g.grant_id::text, g.subject_id::text, s.user_id, g.team_incarnation_id::text,
                  t.team_id, g.security_epoch, to_json(g.scopes) AS scopes
           FROM "LiteLLM_ConnectedAppGrant" g
           JOIN "LiteLLM_ConnectedAppSubject" s USING (subject_id)
           LEFT JOIN "LiteLLM_ConnectedAppTeam" t ON t.incarnation_id = g.team_incarnation_id
           WHERE g.refresh_hash = decode($1, 'hex') AND g.client_id = $2 AND g.resource = $3
             AND g.issuer = $4 AND g.dpop_jkt = $5 AND g.revoked_at IS NULL
             AND g.expires_at > clock_timestamp() AND g.idle_expires_at > clock_timestamp()""",
        digest,
        client_id,
        resource,
        issuer,
        client["dpop_jkt"],
    )
    if grant is None:
        raise InvalidGrant("Refresh grant is unavailable")
    await _lock_grant_identity(tx, grant, client_id)
    renewed: Final = await tx.query_first(
        """UPDATE "LiteLLM_ConnectedAppGrant"
           SET idle_expires_at = least(expires_at, clock_timestamp() + interval '24 hours')
           WHERE grant_id = $1::text::uuid AND revoked_at IS NULL
             AND expires_at > clock_timestamp() AND idle_expires_at > clock_timestamp()
           RETURNING expires_at::text""",
        grant["grant_id"],
    )
    if renewed is None or not isinstance(renewed["expires_at"], str):
        raise InvalidGrant("Refresh grant is unavailable")
    return await create_access_token(
        tx,
        str(grant["grant_id"]),
        refresh_token,
        renewed["expires_at"],
        approved_scopes(grant["scopes"]),
    )


async def create_access_token(
    tx: "PrismaTransaction",
    grant_id: str,
    refresh_token: str,
    deadline: str,
    scopes: Sequence[str],
) -> Mapping[str, object]:
    access_token: Final = new_secret("llmca_at_")
    row: Final = await tx.query_first(
        """WITH clock AS (SELECT clock_timestamp() AS now),
           inserted AS (
               INSERT INTO "LiteLLM_ConnectedAppAccessToken" (token_hash, grant_id, expires_at)
               SELECT decode($1, 'hex'), $2::text::uuid, least($3::timestamptz, now + interval '10 minutes')
               FROM clock WHERE $3::timestamptz >= now + interval '1 second'
               RETURNING expires_at
           )
           SELECT floor(extract(epoch FROM (expires_at - now)))::int AS ttl FROM inserted CROSS JOIN clock""",
        credential_digest("llmca_at_", access_token),
        grant_id,
        deadline,
    )
    if row is None:
        raise InvalidGrant("Grant expired")
    return {
        "token_type": "DPoP",
        "access_token": access_token,
        "expires_in": row["ttl"],
        "refresh_token": refresh_token,
        "scope": " ".join(scopes),
        "grant_expires_at": datetime.fromisoformat(deadline).isoformat(),
    }


async def activate_grant(
    tx: "PrismaTransaction",
    *,
    client_id: str,
    code: Mapping[str, object],
    code_digest: str,
    scopes: Sequence[str],
) -> Mapping[str, object]:
    consumed: Final = await tx.execute_raw(
        """UPDATE "LiteLLM_ConnectedAppCode" SET consumed_at = clock_timestamp()
           WHERE code_hash = decode($1, 'hex') AND consumed_at IS NULL AND invalidated_at IS NULL
             AND expires_at > clock_timestamp()""",
        code_digest,
    )
    if consumed != 1:
        raise InvalidGrant("Authorization code is unavailable")
    grant_id: Final = str(uuid4())
    refresh_token: Final = new_secret("llmca_rt_")
    row: Final = await tx.query_first(
        """INSERT INTO "LiteLLM_ConnectedAppGrant"
           (grant_id, client_id, subject_id, team_incarnation_id, issuer, resource, scopes, dpop_jkt,
            security_epoch, refresh_hash, expires_at, idle_expires_at)
           VALUES ($1::text::uuid, $2, $3::text::uuid, $4::text::uuid, $5, $6,
                   ARRAY(SELECT jsonb_array_elements_text($7::text::jsonb)), $8, $9::bigint,
                   decode($10, 'hex'), $11::timestamptz,
                   least($11::timestamptz, clock_timestamp() + interval '24 hours'))
           RETURNING expires_at::text""",
        grant_id,
        client_id,
        code["subject_id"],
        code["team_incarnation_id"],
        code["issuer"],
        code["resource"],
        json.dumps(tuple(scopes)),
        code["dpop_jkt"],
        code["security_epoch"],
        credential_digest("llmca_rt_", refresh_token),
        code["grant_deadline"],
    )
    if row is None or not isinstance(row["expires_at"], str):
        raise ConnectedAppPolicyUnavailable("Grant deadline is unavailable")
    return await create_access_token(tx, grant_id, refresh_token, row["expires_at"], scopes)
