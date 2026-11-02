//! Signed license and revocation-list documents (§8.17.3, §8.17.8): envelope parsing,
//! domain-separated signing input and payload validation. Signature verification lives in
//! `infra-license`; this module only parses bytes that are handed to it.

use std::collections::BTreeMap;
use std::str::FromStr;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::{SignedDuration, Timestamp};
use serde::Deserialize;
use uuid::Uuid;

use super::feature::{FeatureId, FeatureSet};
use super::limits::Limits;
use crate::ids::LicenseId;

pub const LICENSE_FORMAT: &str = "litellm-rs-license/1";
pub const SRL_FORMAT: &str = "litellm-rs-srl/1";
/// Critical extensions this binary understands; any other `crit` entry rejects the license.
pub const KNOWN_CRITICAL: &[&str] = &[];

const DEFAULT_GRACE_DAYS: u32 = 14;
const MAX_GRACE_DAYS: u32 = 30;
const MAX_WINDOW: SignedDuration = SignedDuration::from_hours(400 * 24);
const WILDCARD_FEATURE: &str = "*";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyPurpose {
    License,
    Srl,
}

impl KeyPurpose {
    pub fn format(self) -> &'static str {
        match self {
            Self::License => LICENSE_FORMAT,
            Self::Srl => SRL_FORMAT,
        }
    }

    pub fn from_format(format: &str) -> Option<KeyPurpose> {
        [Self::License, Self::Srl]
            .into_iter()
            .find(|p| p.format() == format)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DocError {
    #[error("malformed json: {0}")]
    Json(String),
    #[error("unknown document format")]
    Format,
    #[error("field is not unpadded base64url")]
    BadBase64,
    #[error("signature is not exactly 64 bytes")]
    BadSignatureLength,
    #[error("validity window is inverted or longer than 400 days")]
    Window,
    #[error("grace_days exceeds 30")]
    GraceTooLong,
    #[error("unknown critical extension `{0}`")]
    UnknownCritical(String),
}

/// `format ‖ 0x00 ‖ payload`: the format prefix separates license and SRL signatures.
pub fn signing_input(format: &str, payload: &[u8]) -> Vec<u8> {
    [format.as_bytes(), &[0u8], payload].concat()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Envelope {
    pub format: String,
    pub key_id: String,
    pub payload: Vec<u8>,
    pub signature: [u8; 64],
}

#[derive(Deserialize)]
struct RawEnvelope {
    format: String,
    key_id: String,
    payload: String,
    signature: String,
}

fn json_error(e: &serde_json::Error) -> DocError {
    DocError::Json(e.to_string())
}

pub fn parse_envelope(bytes: &[u8]) -> Result<Envelope, DocError> {
    let raw: RawEnvelope = serde_json::from_slice(bytes).map_err(|e| json_error(&e))?;
    if KeyPurpose::from_format(&raw.format).is_none() {
        return Err(DocError::Format);
    }
    let decode = |s: &str| URL_SAFE_NO_PAD.decode(s).map_err(|_| DocError::BadBase64);
    let payload = decode(&raw.payload)?;
    let signature = <[u8; 64]>::try_from(decode(&raw.signature)?.as_slice())
        .map_err(|_| DocError::BadSignatureLength)?;
    Ok(Envelope {
        format: raw.format,
        key_id: raw.key_id,
        payload,
        signature,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedLicense {
    pub license_id: LicenseId,
    pub licensee_name: String,
    pub licensee_contact: String,
    pub install_id: Option<Uuid>,
    pub issued_at: Timestamp,
    pub not_before: Timestamp,
    pub expires_at: Timestamp,
    pub grace_days: u32,
    pub features: FeatureSet,
    pub unknown_features: Vec<String>,
    pub limits: Limits,
    pub unknown_limits: Vec<String>,
    pub min_srl_sequence: Option<u64>,
}

#[derive(Deserialize)]
struct Licensee {
    name: String,
    contact: String,
}

#[derive(Deserialize)]
struct LicensePayload {
    license_id: LicenseId,
    licensee: Licensee,
    #[serde(default)]
    install_id: Option<String>,
    issued_at: Timestamp,
    not_before: Timestamp,
    expires_at: Timestamp,
    #[serde(default)]
    grace_days: Option<u32>,
    features: Vec<String>,
    #[serde(default)]
    limits: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    min_srl_sequence: Option<u64>,
}

#[derive(Deserialize)]
struct CriticalExtensions {
    #[serde(default)]
    crit: Vec<String>,
}

pub fn parse_license_payload(bytes: &[u8]) -> Result<ParsedLicense, DocError> {
    let critical: CriticalExtensions = serde_json::from_slice(bytes).map_err(|e| json_error(&e))?;
    if let Some(unknown) = critical
        .crit
        .iter()
        .find(|c| !KNOWN_CRITICAL.contains(&c.as_str()))
    {
        return Err(DocError::UnknownCritical(unknown.clone()));
    }
    let raw: LicensePayload = serde_json::from_slice(bytes).map_err(|e| json_error(&e))?;
    if raw.not_before > raw.expires_at || raw.expires_at.duration_since(raw.not_before) > MAX_WINDOW
    {
        return Err(DocError::Window);
    }
    let grace_days = raw.grace_days.unwrap_or(DEFAULT_GRACE_DAYS);
    if grace_days > MAX_GRACE_DAYS {
        return Err(DocError::GraceTooLong);
    }
    let install_id = raw
        .install_id
        .as_deref()
        .map(Uuid::try_parse)
        .transpose()
        .map_err(|e| DocError::Json(format!("install_id: {e}")))?;
    let (features, unknown_features) = parse_features(&raw.features);
    let (limits, unknown_limits) = parse_limits(&raw.limits)?;
    Ok(ParsedLicense {
        license_id: raw.license_id,
        licensee_name: raw.licensee.name,
        licensee_contact: raw.licensee.contact,
        install_id,
        issued_at: raw.issued_at,
        not_before: raw.not_before,
        expires_at: raw.expires_at,
        grace_days,
        features,
        unknown_features,
        limits,
        unknown_limits,
        min_srl_sequence: raw.min_srl_sequence,
    })
}

fn parse_features(ids: &[String]) -> (FeatureSet, Vec<String>) {
    ids.iter().fold(
        (FeatureSet::empty(), Vec::new()),
        |(mut set, mut unknown), id| {
            if id == WILDCARD_FEATURE {
                set = FeatureSet::all();
            } else {
                match FeatureId::from_str(id) {
                    Ok(f) => set.insert(f),
                    Err(_) => unknown.push(id.clone()),
                }
            }
            (set, unknown)
        },
    )
}

fn parse_limits(
    raw: &BTreeMap<String, serde_json::Value>,
) -> Result<(Limits, Vec<String>), DocError> {
    let known = |name: &str| -> Result<Option<u64>, DocError> {
        match raw.get(name) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .map(Some)
                .ok_or_else(|| DocError::Json(format!("limits.{name}: expected unsigned integer"))),
        }
    };
    let limits = Limits {
        max_users: known(Limits::MAX_USERS)?,
        max_orgs: known(Limits::MAX_ORGS)?,
        max_teams: known(Limits::MAX_TEAMS)?,
        max_idp_users: known(Limits::MAX_IDP_USERS)?,
    };
    let unknown = raw
        .keys()
        .filter(|k| !Limits::NAMES.contains(&k.as_str()))
        .cloned()
        .collect();
    Ok((limits, unknown))
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Revocation {
    pub license_id: LicenseId,
    pub revoked_at: Timestamp,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ParsedSrl {
    pub srl_id: String,
    pub sequence: u64,
    pub issued_at: Timestamp,
    pub revoked: Vec<Revocation>,
}

pub fn parse_srl_payload(bytes: &[u8]) -> Result<ParsedSrl, DocError> {
    serde_json::from_slice(bytes).map_err(|e| json_error(&e))
}
