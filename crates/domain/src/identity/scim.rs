//! SCIM v2 rules: filters, PATCH semantics, the destructive-change guard, token format and the
//! grants a SCIM group membership earns (design §8.21.7; RFC 7644), all pure.

use std::collections::{BTreeMap, BTreeSet};

use jiff::{SignedDuration, Timestamp};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use ulid::Ulid;

use super::login::{email_domain_of, normalize_login_name, sanitize_display_name};
use super::mapping::{GrantTarget, MappingMatch, MappingTarget, RoleMapping, effective_grants};
use super::provider::{GuardConfig, ProviderScope};
use crate::authz::{Role, role_rank};
use crate::ids::{IdentityProviderId, OrgId, RoleMappingId, TeamId, UserId};
use crate::keys::{KeyFormatError, KeyPrefix, ParsedKey, parse_marked, render_marked};

/// A SCIM error; the names of `scim_type` are those of RFC 7644 §3.12. Messages are fixed text
/// and never echo request content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ScimError {
    #[error("the filter is not supported")]
    InvalidFilter,
    #[error("the path is not valid")]
    InvalidPath,
    #[error("a value is not valid")]
    InvalidValue,
    #[error("the attribute cannot be modified")]
    Mutability,
    #[error("the value is already in use")]
    Uniqueness,
    #[error("the operation names nothing to change")]
    NoTarget,
    #[error("the request is too large")]
    TooMany,
}

impl ScimError {
    pub fn scim_type(self) -> &'static str {
        match self {
            ScimError::InvalidFilter => "invalidFilter",
            ScimError::InvalidPath => "invalidPath",
            ScimError::InvalidValue => "invalidValue",
            ScimError::Mutability => "mutability",
            ScimError::Uniqueness => "uniqueness",
            ScimError::NoTarget => "noTarget",
            ScimError::TooMany => "tooMany",
        }
    }
}

pub const USER_SCHEMA: &str = "urn:ietf:params:scim:schemas:core:2.0:User";
pub const GROUP_SCHEMA: &str = "urn:ietf:params:scim:schemas:core:2.0:Group";
pub const PATCH_SCHEMA: &str = "urn:ietf:params:scim:api:messages:2.0:PatchOp";

const MAX_FILTER_VALUE: usize = 512;
const MAX_PATH: usize = 256;
const MAX_OPERATIONS: usize = 1000;
const MAX_MEMBERS: usize = 10_000;
const MAX_NAME: usize = 255;
/// The domain every just-in-time placeholder e-mail lives under; a SCIM user can never hold it.
const PLACEHOLDER_TLD: &str = "invalid";

/// The only filters SCIM clients of this gateway may use (§8.21.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScimFilter {
    UserNameEq(String),
    ExternalIdEq(String),
    DisplayNameEq(String),
}

/// `attr eq "value"` with `attr` one of `userName`, `externalId`, `displayName` (any case) and
/// the value a JSON string; anything else is `InvalidFilter`.
pub fn parse_filter(s: &str) -> Result<ScimFilter, ScimError> {
    let (attr, rest) = s
        .trim()
        .split_once(char::is_whitespace)
        .ok_or(ScimError::InvalidFilter)?;
    let (op, value) = rest
        .trim_start()
        .split_once(char::is_whitespace)
        .ok_or(ScimError::InvalidFilter)?;
    if !op.eq_ignore_ascii_case("eq") {
        return Err(ScimError::InvalidFilter);
    }
    let value: String = serde_json::from_str(value.trim()).map_err(|_| ScimError::InvalidFilter)?;
    if value.len() > MAX_FILTER_VALUE {
        return Err(ScimError::InvalidFilter);
    }
    match attr.to_ascii_lowercase().as_str() {
        "username" => Ok(ScimFilter::UserNameEq(value)),
        "externalid" => Ok(ScimFilter::ExternalIdEq(value)),
        "displayname" => Ok(ScimFilter::DisplayNameEq(value)),
        _ => Err(ScimError::InvalidFilter),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchKind {
    Add,
    Remove,
    Replace,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PatchOp {
    pub op: PatchKind,
    pub path: Option<String>,
    pub value: Option<Value>,
}

/// The operations of a `PatchOp` message; the operation name is matched in any case.
pub fn parse_patch(body: &Value) -> Result<Vec<PatchOp>, ScimError> {
    let schemas = body.get("schemas").and_then(Value::as_array);
    if !schemas.is_some_and(|s| s.iter().any(|v| v.as_str() == Some(PATCH_SCHEMA))) {
        return Err(ScimError::InvalidValue);
    }
    let operations = body
        .get("Operations")
        .and_then(Value::as_array)
        .filter(|ops| !ops.is_empty())
        .ok_or(ScimError::InvalidValue)?;
    if operations.len() > MAX_OPERATIONS {
        return Err(ScimError::TooMany);
    }
    operations.iter().map(parse_operation).collect()
}

fn parse_operation(op: &Value) -> Result<PatchOp, ScimError> {
    let kind = match op
        .get("op")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("add") => PatchKind::Add,
        Some("remove") => PatchKind::Remove,
        Some("replace") => PatchKind::Replace,
        _ => return Err(ScimError::InvalidValue),
    };
    let path = match op.get("path") {
        None | Some(Value::Null) => None,
        Some(Value::String(path)) => Some(valid_path(path)?),
        Some(_) => return Err(ScimError::InvalidPath),
    };
    Ok(PatchOp {
        op: kind,
        path,
        value: op.get("value").filter(|v| !v.is_null()).cloned(),
    })
}

fn valid_path(path: &str) -> Result<String, ScimError> {
    let allowed = |c: char| {
        c.is_ascii_alphanumeric()
            || matches!(c, '.' | ':' | '-' | '_' | '[' | ']' | '"' | ' ' | '=' | '$')
    };
    if path.is_empty() || path.len() > MAX_PATH || !path.chars().all(allowed) {
        return Err(ScimError::InvalidPath);
    }
    Ok(path.to_owned())
}

/// A user as SCIM sees it; `user_name` is the normalized e-mail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimUser {
    pub user_name: String,
    pub external_id: Option<String>,
    pub display_name: Option<String>,
    pub active: bool,
}

/// What a request changes; `None` leaves an attribute as it is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScimUserChange {
    pub user_name: Option<String>,
    pub external_id: Option<Option<String>>,
    pub display_name: Option<Option<String>>,
    pub active: Option<bool>,
}

impl ScimUserChange {
    pub fn is_empty(&self) -> bool {
        *self == ScimUserChange::default()
    }
}

/// The `userName` of a user: an e-mail address with a real domain. The placeholder domain of
/// just-in-time users is refused, so SCIM can never claim or vouch for such an address.
pub fn validate_user_name(raw: &str) -> Result<String, ScimError> {
    let name = normalize_login_name(raw);
    let domain = email_domain_of(&name).ok_or(ScimError::InvalidValue)?;
    let placeholder = domain.rsplit('.').next() == Some(PLACEHOLDER_TLD);
    if placeholder || name.chars().any(char::is_whitespace) {
        return Err(ScimError::InvalidValue);
    }
    Ok(name)
}

fn bounded_text(value: &Value) -> Result<String, ScimError> {
    let text = value.as_str().ok_or(ScimError::InvalidValue)?;
    if text.is_empty() || text.len() > MAX_NAME {
        return Err(ScimError::InvalidValue);
    }
    Ok(text.to_owned())
}

fn display_name_of(value: &Value) -> Result<Option<String>, ScimError> {
    let text = value.as_str().ok_or(ScimError::InvalidValue)?;
    if text.len() > MAX_NAME {
        return Err(ScimError::InvalidValue);
    }
    match (text.is_empty(), sanitize_display_name(text)) {
        (true, _) => Ok(None),
        (false, Some(name)) => Ok(Some(name)),
        (false, None) => Err(ScimError::InvalidValue),
    }
}

/// `true` and `false` as a JSON boolean or, as Entra sends it, a string in any case.
fn bool_of(value: &Value) -> Result<bool, ScimError> {
    match value {
        Value::Bool(b) => Ok(*b),
        Value::String(s) if s.eq_ignore_ascii_case("true") => Ok(true),
        Value::String(s) if s.eq_ignore_ascii_case("false") => Ok(false),
        _ => Err(ScimError::InvalidValue),
    }
}

fn has_schema(body: &Value, schema: &str) -> bool {
    body.get("schemas")
        .and_then(Value::as_array)
        .is_some_and(|s| s.iter().any(|v| v.as_str() == Some(schema)))
}

fn name_object_display(body: &Value) -> Option<String> {
    let name = body.get("name")?;
    let text = |key: &str| name.get(key).and_then(Value::as_str);
    let joined = [text("givenName"), text("familyName")]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" ");
    text("formatted")
        .map(str::to_owned)
        .or_else(|| (!joined.is_empty()).then_some(joined))
        .and_then(|n| sanitize_display_name(&n))
}

/// A User resource of a POST or PUT body. `displayName` falls back to the `name` object, and
/// every attribute the gateway does not store is ignored.
/// A User resource of a POST body: an absent `active` means `true`.
pub fn parse_user(body: &Value) -> Result<ScimUser, ScimError> {
    parse_user_with(body, true)
}

/// A User resource of a PUT body: an absent `active` keeps `default_active`, the current state,
/// so a push that omits it neither reactivates nor deactivates.
pub fn parse_user_with(body: &Value, default_active: bool) -> Result<ScimUser, ScimError> {
    if !has_schema(body, USER_SCHEMA) {
        return Err(ScimError::InvalidValue);
    }
    let user_name = validate_user_name(
        body.get("userName")
            .and_then(Value::as_str)
            .ok_or(ScimError::InvalidValue)?,
    )?;
    let external_id = body
        .get("externalId")
        .filter(|v| !v.is_null())
        .map(bounded_text)
        .transpose()?;
    let display_name = match body.get("displayName").filter(|v| !v.is_null()) {
        Some(value) => display_name_of(value)?,
        None => name_object_display(body),
    };
    let active = body
        .get("active")
        .filter(|v| !v.is_null())
        .map(bool_of)
        .transpose()?
        .unwrap_or(default_active);
    Ok(ScimUser {
        user_name,
        external_id,
        display_name,
        active,
    })
}

/// What `new` changes about `current`; an unchanged attribute is `None`.
pub fn diff_user(current: &ScimUser, new: &ScimUser) -> ScimUserChange {
    ScimUserChange {
        user_name: (current.user_name != new.user_name).then(|| new.user_name.clone()),
        external_id: (current.external_id != new.external_id).then(|| new.external_id.clone()),
        display_name: (current.display_name != new.display_name).then(|| new.display_name.clone()),
        active: (current.active != new.active).then_some(new.active),
    }
}

const USER_PREFIX: &str = "urn:ietf:params:scim:schemas:core:2.0:user:";
const GROUP_PREFIX: &str = "urn:ietf:params:scim:schemas:core:2.0:group:";

fn local_attribute(path: &str, prefix: &str) -> String {
    let lower = path.to_ascii_lowercase();
    lower.strip_prefix(prefix).unwrap_or(&lower).to_owned()
}

/// Applies `ops` in order to a copy of `current` and returns what differs. Attributes the
/// gateway does not store (`emails`, `name.*`, ...) are accepted and ignored, as IdPs send them
/// on every push; `id`, `meta` and `groups` are read-only.
pub fn apply_user_patch(current: &ScimUser, ops: &[PatchOp]) -> Result<ScimUserChange, ScimError> {
    let mut target = current.clone();
    for op in ops {
        match (&op.path, &op.value) {
            (Some(path), value) => {
                set_user_attribute(
                    &mut target,
                    &local_attribute(path, USER_PREFIX),
                    op.op,
                    value.as_ref(),
                )?;
            }
            (None, _) if op.op == PatchKind::Remove => return Err(ScimError::NoTarget),
            (None, Some(Value::Object(fields))) => {
                for (name, value) in fields {
                    set_user_attribute(
                        &mut target,
                        &name.to_ascii_lowercase(),
                        op.op,
                        Some(value),
                    )?;
                }
            }
            (None, _) => return Err(ScimError::InvalidValue),
        }
    }
    Ok(diff_user(current, &target))
}

fn set_user_attribute(
    target: &mut ScimUser,
    attribute: &str,
    kind: PatchKind,
    value: Option<&Value>,
) -> Result<(), ScimError> {
    let removing = kind == PatchKind::Remove;
    let required = || value.ok_or(ScimError::InvalidValue);
    match attribute {
        "active" if removing => Err(ScimError::InvalidValue),
        "active" => {
            target.active = bool_of(required()?)?;
            Ok(())
        }
        "username" if removing => Err(ScimError::Mutability),
        "username" => {
            target.user_name =
                validate_user_name(required()?.as_str().ok_or(ScimError::InvalidValue)?)?;
            Ok(())
        }
        "displayname" => {
            target.display_name = if removing {
                None
            } else {
                display_name_of(required()?)?
            };
            Ok(())
        }
        "externalid" => {
            target.external_id = if removing {
                None
            } else {
                Some(bounded_text(required()?)?)
            };
            Ok(())
        }
        "id" | "meta" | "groups" => Err(ScimError::Mutability),
        _ => Ok(()),
    }
}

/// A Group resource of a POST or PUT body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScimGroup {
    pub display_name: String,
    pub external_id: Option<String>,
    pub members: BTreeSet<UserId>,
}

fn member_ids(value: &Value) -> Result<BTreeSet<UserId>, ScimError> {
    let list = value.as_array().ok_or(ScimError::InvalidValue)?;
    if list.len() > MAX_MEMBERS {
        return Err(ScimError::TooMany);
    }
    list.iter()
        .map(|m| {
            m.get("value")
                .and_then(Value::as_str)
                .and_then(|id| id.parse().ok())
                .ok_or(ScimError::InvalidValue)
        })
        .collect()
}

pub fn parse_group(body: &Value) -> Result<ScimGroup, ScimError> {
    if !has_schema(body, GROUP_SCHEMA) {
        return Err(ScimError::InvalidValue);
    }
    let display_name = group_name(body.get("displayName").ok_or(ScimError::InvalidValue)?)?;
    let external_id = body
        .get("externalId")
        .filter(|v| !v.is_null())
        .map(bounded_text)
        .transpose()?;
    let members = body
        .get("members")
        .filter(|v| !v.is_null())
        .map(member_ids)
        .transpose()?
        .unwrap_or_default();
    Ok(ScimGroup {
        display_name,
        external_id,
        members,
    })
}

fn group_name(value: &Value) -> Result<String, ScimError> {
    display_name_of(value)?.ok_or(ScimError::InvalidValue)
}

/// What a request changes about a group: members to add and to remove (each relative to the
/// current members), and a new name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupChange {
    pub add: BTreeSet<UserId>,
    pub remove: BTreeSet<UserId>,
    pub display_name: Option<String>,
}

impl GroupChange {
    pub fn is_empty(&self) -> bool {
        *self == GroupChange::default()
    }
}

/// What making the members `new` (and the name `display_name`) changes about `current`.
pub fn diff_group(
    current_members: &BTreeSet<UserId>,
    new_members: &BTreeSet<UserId>,
    display_name: Option<String>,
) -> GroupChange {
    GroupChange {
        add: new_members.difference(current_members).copied().collect(),
        remove: current_members.difference(new_members).copied().collect(),
        display_name,
    }
}

/// Applies `ops` in order to a copy of the members and returns the difference. Only `members`
/// and `displayName` act; other attributes are accepted and ignored.
pub fn apply_group_patch(
    current_members: &BTreeSet<UserId>,
    ops: &[PatchOp],
) -> Result<GroupChange, ScimError> {
    let mut members = current_members.clone();
    let mut name = None;
    for op in ops {
        match (&op.path, &op.value) {
            (Some(path), value) => {
                set_group_attribute(&mut members, &mut name, path, op.op, value.as_ref())?;
            }
            (None, _) if op.op == PatchKind::Remove => return Err(ScimError::NoTarget),
            (None, Some(Value::Object(fields))) => {
                for (attribute, value) in fields {
                    set_group_attribute(&mut members, &mut name, attribute, op.op, Some(value))?;
                }
            }
            (None, _) => return Err(ScimError::InvalidValue),
        }
    }
    Ok(diff_group(current_members, &members, name))
}

fn set_group_attribute(
    members: &mut BTreeSet<UserId>,
    name: &mut Option<String>,
    raw: &str,
    kind: PatchKind,
    value: Option<&Value>,
) -> Result<(), ScimError> {
    let attribute = local_attribute(raw, GROUP_PREFIX);
    match (attribute.as_str(), kind) {
        ("displayname", PatchKind::Remove) => Err(ScimError::Mutability),
        ("displayname", _) => {
            *name = Some(group_name(value.ok_or(ScimError::InvalidValue)?)?);
            Ok(())
        }
        ("members", PatchKind::Remove) => {
            match value {
                None => members.clear(),
                Some(listed) => {
                    for id in member_ids(listed)? {
                        members.remove(&id);
                    }
                }
            }
            Ok(())
        }
        ("members", PatchKind::Add) => {
            members.extend(member_ids(value.ok_or(ScimError::InvalidValue)?)?);
            Ok(())
        }
        ("members", PatchKind::Replace) => {
            *members = member_ids(value.ok_or(ScimError::InvalidValue)?)?;
            Ok(())
        }
        ("id" | "meta", _) => Err(ScimError::Mutability),
        (selector, kind) if selector.starts_with("members[") => {
            let id = member_selector(raw)?;
            if kind == PatchKind::Remove {
                members.remove(&id);
                Ok(())
            } else {
                Err(ScimError::InvalidPath)
            }
        }
        _ => Ok(()),
    }
}

/// The user id of `members[value eq "<id>"]`.
fn member_selector(path: &str) -> Result<UserId, ScimError> {
    const HEAD: &str = "members[";
    let inner = path
        .get(..HEAD.len())
        .filter(|head| head.eq_ignore_ascii_case(HEAD))
        .and_then(|_| path.get(HEAD.len()..))
        .and_then(|rest| rest.strip_suffix(']'))
        .ok_or(ScimError::InvalidPath)?;
    let (attribute, rest) = inner.split_once(' ').ok_or(ScimError::InvalidPath)?;
    let (op, quoted) = rest.split_once(' ').ok_or(ScimError::InvalidPath)?;
    let id = quoted
        .strip_prefix('"')
        .and_then(|q| q.strip_suffix('"'))
        .ok_or(ScimError::InvalidPath)?;
    if !attribute.eq_ignore_ascii_case("value") || !op.eq_ignore_ascii_case("eq") {
        return Err(ScimError::InvalidPath);
    }
    id.parse().map_err(|_| ScimError::InvalidPath)
}

/// A change whose destructive reach the guard counts.
#[derive(Debug, Clone, Copy)]
pub enum ScimChange<'a> {
    User(&'a ScimUserChange),
    Group(&'a GroupChange),
}

/// People affected by a destructive change: one for a deactivation, the removed members for a
/// group change (a replacement by a smaller set counts the difference).
pub fn destructive_count(change: ScimChange<'_>) -> u64 {
    match change {
        ScimChange::User(c) => u64::from(c.active == Some(false)),
        ScimChange::Group(c) => u64::try_from(c.remove.len()).unwrap_or(u64::MAX),
    }
}

/// Destructive operations per minute bucket (minutes since the epoch).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GuardWindow {
    pub buckets: BTreeMap<i64, u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardDecision {
    Proceed,
    Trip { retry_after_s: u64 },
}

/// The most destructive operations a window may hold: `max(threshold_min, ceil(pct x active))`.
pub fn guard_threshold(cfg: &GuardConfig, active_managed_users: u64) -> u64 {
    let proportional = (cfg.threshold_pct * Decimal::from(active_managed_users))
        .ceil()
        .to_u64()
        .unwrap_or(u64::MAX);
    proportional.max(u64::from(cfg.threshold_min))
}

/// Admits `affected` destructive operations at `now`, or trips. Buckets older than the window
/// are dropped first. Inside an approval (`approved_until`) every request proceeds but still
/// counts. A tripped request is not counted, so the window drains only as time passes.
pub fn guard_admit(
    w: &mut GuardWindow,
    now_min: i64,
    affected: u64,
    active_managed_users: u64,
    cfg: &GuardConfig,
    approved_until: Option<Timestamp>,
    now: Timestamp,
) -> GuardDecision {
    let window_min = i64::from(cfg.window_s / 60).max(1);
    w.buckets
        .retain(|minute, _| *minute > now_min.saturating_sub(window_min));
    let total: u64 = w.buckets.values().fold(0, |a, n| a.saturating_add(*n));
    let threshold = guard_threshold(cfg, active_managed_users);
    let approved = approved_until.is_some_and(|until| now < until);
    if approved || total.saturating_add(affected) <= threshold {
        if affected > 0 {
            let bucket = w.buckets.entry(now_min).or_insert(0);
            *bucket = bucket.saturating_add(affected);
        }
        return GuardDecision::Proceed;
    }
    let excess = total.saturating_add(affected).saturating_sub(threshold);
    GuardDecision::Trip {
        retry_after_s: retry_after(w, window_min, now, excess, cfg.window_s),
    }
}

/// Seconds until enough old buckets leave the window to free `excess` operations; a request
/// larger than the threshold itself waits a whole window.
fn retry_after(
    w: &GuardWindow,
    window_min: i64,
    now: Timestamp,
    excess: u64,
    window_s: u32,
) -> u64 {
    let mut freed = 0_u64;
    for (minute, count) in &w.buckets {
        freed = freed.saturating_add(*count);
        if freed >= excess {
            let frees_at = minute.saturating_add(window_min).saturating_mul(60);
            return u64::try_from(frees_at.saturating_sub(now.as_second()))
                .unwrap_or(1)
                .max(1);
        }
    }
    u64::from(window_s)
}

pub const TOKEN_MARKER: &str = "scim-";
/// Valid tokens a provider may hold at once, so a token can be rotated without downtime.
pub const MAX_ACTIVE_TOKENS: u64 = 2;
pub const DEFAULT_TOKEN_TTL: SignedDuration = SignedDuration::from_hours(24 * 365);
pub const MAX_TOKEN_TTL: SignedDuration = SignedDuration::from_hours(24 * 365 * 2);
/// `last_used_at` is written at most this often per token.
pub const LAST_USED_THROTTLE_S: i64 = 60;

/// `scim-<prefix8>-<secret32>` from raw random bytes.
pub fn render_token(
    prefix_bytes: &[u8],
    secret_bytes: &[u8],
) -> Result<(SecretValue, KeyPrefix), KeyFormatError> {
    render_marked(TOKEN_MARKER, prefix_bytes, secret_bytes)
}

/// Strict `^scim-[0-9A-Za-z]{8}-[0-9A-Za-z]{32}$`; anything else is never looked up.
pub fn parse_token(token: &str) -> Result<ParsedKey, KeyFormatError> {
    parse_marked(TOKEN_MARKER, token)
}

/// The expiry of a token created at `now` with the requested lifetime: one year by default, at
/// most two; `None` for a lifetime that is not positive or too long.
pub fn token_expires_at(now: Timestamp, requested: Option<SignedDuration>) -> Option<Timestamp> {
    let ttl = requested.unwrap_or(DEFAULT_TOKEN_TTL);
    if ttl <= SignedDuration::ZERO || ttl > MAX_TOKEN_TTL {
        return None;
    }
    now.checked_add(ttl).ok()
}

/// A SCIM group a user belongs to, with the team it feeds, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupFacts {
    pub name: String,
    pub team: Option<(OrgId, TeamId)>,
}

/// What the provider grants a user it manages from the user's SCIM groups: `member` of each
/// group's team and whatever the provider's `scim_group` mappings add, all passing the ceiling
/// chain of the provider (scope and `max_role`). Where two grants name one location the higher
/// role wins, since a user holds one membership per location.
pub fn scim_desired_grants(
    provider: IdentityProviderId,
    scope: ProviderScope,
    max_role: Role,
    mappings: &[RoleMapping],
    groups: &[GroupFacts],
) -> BTreeSet<GrantTarget> {
    let defaults = groups.iter().filter_map(|g| {
        g.team.map(|(org, team)| RoleMapping {
            id: RoleMappingId::new(Ulid::nil()),
            match_: MappingMatch::ScimGroup(g.name.clone()),
            target: MappingTarget::Team(org, team, Role::Member),
            confirm_platform_role: false,
        })
    });
    let all: Vec<RoleMapping> = mappings.iter().cloned().chain(defaults).collect();
    let assertion = super::login::VerifiedAssertion {
        provider,
        subject: String::new(),
        email: None,
        email_verified: None,
        tenant: None,
        display_name: None,
        groups: groups.iter().map(|g| g.name.clone()).collect(),
        claims: BTreeMap::new(),
    };
    let earned = effective_grants(&all, &assertion, scope, max_role).grants;
    let mut best: BTreeMap<(Option<OrgId>, Option<TeamId>), GrantTarget> = BTreeMap::new();
    for grant in earned {
        let location = match grant {
            MappingTarget::Platform(_) => (None, None),
            MappingTarget::Org(org, _) => (Some(org), None),
            MappingTarget::Team(org, team, _) => (Some(org), Some(team)),
        };
        let keep_existing = best
            .get(&location)
            .is_some_and(|held| role_rank(held.role()) <= role_rank(grant.role()));
        if !keep_existing {
            best.insert(location, grant);
        }
    }
    best.into_values().collect()
}
