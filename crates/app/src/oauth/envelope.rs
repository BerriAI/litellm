//! Bridge envelopes (design §8.10.12 "bridge 信封"): the upstream access and refresh tokens of an
//! `OAuthDelegate` server wrapped for the client to hold, so the gateway stores nothing.
//!
//! An envelope is a compact JWS of the gateway's own key ring (`iss = {public_base_url}#bridge`)
//! whose `env` member is the upstream token sealed with AES-256-GCM under the `bridge_envelope`
//! subkey. The signature proves who issued it and that nothing was changed; the AEAD, whose
//! associated data binds kind, server, subject and expiry, keeps the token secret. Subkeys derive
//! from the KEKs, so an envelope sealed before a rotation still opens during the grace period.
//! An envelope never appears in a log, a span or a `Debug` rendering.

use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_domain::ids::{McpServerId, TeamId};
use litellm_ports::clock::Clock;
use litellm_ports::oauth::EnvelopeJws;
use litellm_ports::secrets::SubkeyPurpose;
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{OAuthConfig, OAuthError, Sealer, SharedKeys};

/// The longest an access envelope lives, whatever the upstream token's lifetime says.
const MAX_ACCESS_ENVELOPE: Duration = Duration::from_secs(3_600);
/// The longest a refresh envelope lives.
const MAX_REFRESH_ENVELOPE: Duration = Duration::from_secs(14 * 86_400);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeKind {
    Access,
    Refresh,
}

impl EnvelopeKind {
    fn name(self) -> &'static str {
        match self {
            EnvelopeKind::Access => "access",
            EnvelopeKind::Refresh => "refresh",
        }
    }
}

/// Why an envelope was not opened. None of them carries the envelope or the inner token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EnvelopeRefusal {
    #[error("not an envelope of this gateway")]
    NotAnEnvelope,
    #[error("the envelope expired")]
    Expired,
    #[error("the envelope is of another kind")]
    WrongKind,
    #[error("the envelope does not open")]
    Unreadable,
}

/// What a client gets back from the token endpoint for a bridged authorization.
#[derive(Debug, Clone)]
pub struct SealedPair {
    pub access: SecretValue,
    pub refresh: Option<SecretValue>,
    pub expires_in: Duration,
}

/// The tokens an upstream authorization server issued, to be wrapped.
pub struct UpstreamTokens<'a> {
    pub server: McpServerId,
    /// The gateway principal the authorization was made for: the user id, or the key id of a
    /// key holder.
    pub subject: &'a str,
    /// The team the authorization was made for, when the user named one. The envelope binds it,
    /// and admission serves that team only while the user is still a member.
    pub team: Option<TeamId>,
    pub access: &'a SecretValue,
    pub refresh: Option<&'a SecretValue>,
    pub expires_in: Duration,
}

/// An opened envelope: whose it is, which server it is for, and the upstream token inside.
pub struct Opened {
    pub server: McpServerId,
    pub subject: String,
    pub team: Option<TeamId>,
    pub token: SecretValue,
}

impl std::fmt::Debug for Opened {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Opened")
            .field("server", &self.server)
            .field("subject", &self.subject)
            .field("team", &self.team)
            .finish_non_exhaustive()
    }
}

#[derive(Serialize, Deserialize)]
struct Inner {
    token: String,
}

pub struct BridgeEnvelopes {
    jws: Arc<dyn EnvelopeJws>,
    sealer: Sealer<SharedKeys>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

fn aad(kind: EnvelopeKind, server: &str, subject: &str, team: Option<&str>, exp: i64) -> Vec<u8> {
    format!(
        "lgw-bridge-v1|{}|{server}|{subject}|{}|{exp}",
        kind.name(),
        team.unwrap_or_default()
    )
    .into_bytes()
}

impl BridgeEnvelopes {
    pub fn new(
        jws: Arc<dyn EnvelopeJws>,
        keys: SharedKeys,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> BridgeEnvelopes {
        BridgeEnvelopes {
            jws,
            sealer: Sealer::new(keys, SubkeyPurpose::BridgeEnvelope),
            clock,
            cfg,
        }
    }

    fn issuer(&self) -> String {
        format!("{}#bridge", self.cfg.issuer())
    }

    fn wrap(
        &self,
        kind: EnvelopeKind,
        server: McpServerId,
        subject: &str,
        team: Option<TeamId>,
        token: &SecretValue,
        lifetime: Duration,
    ) -> Result<SecretValue, OAuthError> {
        let exp = self
            .clock
            .now()
            .as_second()
            .saturating_add(i64::try_from(lifetime.as_secs()).unwrap_or(0));
        let inner = serde_json::to_vec(&Inner {
            token: token.expose().to_owned(),
        })
        .map_err(|_| OAuthError::server_error())?;
        let sealed = self.sealer.seal(
            &aad(
                kind,
                &server.to_string(),
                subject,
                team.map(|team| team.to_string()).as_deref(),
                exp,
            ),
            &inner,
        )?;
        let mut claims = Map::new();
        claims.insert("iss".to_owned(), json!(self.issuer()));
        claims.insert("typ".to_owned(), json!(kind.name()));
        claims.insert("server_id".to_owned(), json!(server.to_string()));
        claims.insert("sub".to_owned(), json!(subject));
        if let Some(team) = team {
            claims.insert("team_id".to_owned(), json!(team.to_string()));
        }
        claims.insert("exp".to_owned(), json!(exp));
        claims.insert("env".to_owned(), json!(URL_SAFE_NO_PAD.encode(sealed)));
        self.jws
            .sign(&claims)
            .map(SecretValue::new)
            .map_err(|_| OAuthError::server_error())
    }

    /// Wraps the tokens of an upstream authorization. The access envelope lives as long as the
    /// upstream access token, at most an hour; the refresh envelope at most fourteen days.
    pub fn seal(&self, tokens: UpstreamTokens<'_>) -> Result<SealedPair, OAuthError> {
        let expires_in = tokens.expires_in.min(MAX_ACCESS_ENVELOPE);
        let access = self.wrap(
            EnvelopeKind::Access,
            tokens.server,
            tokens.subject,
            tokens.team,
            tokens.access,
            expires_in,
        )?;
        let refresh = tokens
            .refresh
            .map(|refresh| {
                self.wrap(
                    EnvelopeKind::Refresh,
                    tokens.server,
                    tokens.subject,
                    tokens.team,
                    refresh,
                    MAX_REFRESH_ENVELOPE,
                )
            })
            .transpose()?;
        Ok(SealedPair {
            access,
            refresh,
            expires_in,
        })
    }

    /// Whether `token` says it is an envelope of this gateway (its unverified payload names the
    /// bridge issuer), whether or not it verifies. A token that does and does not open was altered
    /// or forged, and is refused instead of being taken for an upstream's own token.
    pub fn claims_to_be_envelope(&self, token: &SecretValue) -> bool {
        let mut parts = token.expose().split('.');
        let (Some(_), Some(payload), Some(_), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return false;
        };
        URL_SAFE_NO_PAD
            .decode(payload)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Map<String, Value>>(&bytes).ok())
            .and_then(|claims| claims.get("iss").and_then(Value::as_str).map(str::to_owned))
            .is_some_and(|issuer| issuer == self.issuer())
    }

    /// Opens an envelope of `kind`. The signature, the issuer, the kind and the expiry are checked
    /// before the AEAD is tried, and the AEAD binds the claims again.
    pub fn open(
        &self,
        envelope: &SecretValue,
        kind: EnvelopeKind,
    ) -> Result<Opened, EnvelopeRefusal> {
        let claims = self
            .jws
            .verify(envelope.expose())
            .map_err(|_| EnvelopeRefusal::NotAnEnvelope)?;
        let text = |name: &str| claims.get(name).and_then(Value::as_str);
        if text("iss") != Some(self.issuer().as_str()) {
            return Err(EnvelopeRefusal::NotAnEnvelope);
        }
        if text("typ") != Some(kind.name()) {
            return Err(EnvelopeRefusal::WrongKind);
        }
        let exp = claims
            .get("exp")
            .and_then(Value::as_i64)
            .ok_or(EnvelopeRefusal::NotAnEnvelope)?;
        if exp <= self.clock.now().as_second() {
            return Err(EnvelopeRefusal::Expired);
        }
        let (Some(server), Some(subject), Some(env)) =
            (text("server_id"), text("sub"), text("env"))
        else {
            return Err(EnvelopeRefusal::NotAnEnvelope);
        };
        let team = text("team_id");
        let sealed = URL_SAFE_NO_PAD
            .decode(env)
            .map_err(|_| EnvelopeRefusal::NotAnEnvelope)?;
        let plain = self
            .sealer
            .open(&aad(kind, server, subject, team, exp), &sealed)
            .map_err(|_| EnvelopeRefusal::Unreadable)?
            .ok_or(EnvelopeRefusal::Unreadable)?;
        let inner: Inner =
            serde_json::from_slice(&plain).map_err(|_| EnvelopeRefusal::Unreadable)?;
        Ok(Opened {
            server: server.parse().map_err(|_| EnvelopeRefusal::NotAnEnvelope)?,
            subject: subject.to_owned(),
            team: team
                .map(|team| team.parse().map_err(|_| EnvelopeRefusal::NotAnEnvelope))
                .transpose()?,
            token: SecretValue::new(inner.token),
        })
    }
}

/// The double credential rule of an admission that presents both a gateway credential and an
/// envelope (design §8.10.12): both must stand for the same principal.
pub fn same_principal(gateway_subject: &str, envelope: &Opened) -> bool {
    gateway_subject == envelope.subject
}
