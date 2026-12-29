//! A virtual key as the auth cache holds it, as far as the Rust host reads it. Each field is taken
//! apart by name, so a field added to the cached key does not compile here until it is honored,
//! left to a host step or named as one no step is asked about.

use std::sync::Arc;

use jiff::{Timestamp, civil::DateTime, tz::TimeZone};
use litellm_gateway_auth_core::{
    KeyHash, StoredKey,
    authn::key::{KeyRecord, Keyed},
    authz::ModelList,
    record::Budget,
};
use litellm_python_compat::datetime::IsoDateTime;
use litellm_redis_store::auth_cache::KeyEntry;
use serde_json::Map;

use super::{
    carried::{Carried, carried, newer},
    metadata::{self, Metadata},
    route_grants,
};
use crate::callbacks::parallel_request_limiter::{KeyLimits, ModelLimits};

/// The team the core reads no team row for, so no step declines a key in it.
const UI_TEAM: &str = "litellm-dashboard";

/// A virtual key the Rust host read, with what the host's own steps read of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Key {
    pub(super) record: KeyRecord,
    /// The key's `models` list, which the auth core decides model access on.
    models: Arc<[String]>,
    /// The key's `allowed_routes`, the routes its calls may reach. An empty list names every route.
    allowed_routes: Arc<[String]>,
    /// The key's own rate limits, which the limiter enforces.
    limits: KeyLimits,
    /// The priority class the key's `metadata.priority` names, which reserves it a share of a
    /// model group's capacity.
    priority: Option<Arc<str>>,
    /// The key's `key_alias`, which its calls are logged under.
    alias: Option<Arc<str>>,
    /// The key's `key_name`, its masked text, which names it when it is over budget.
    name: Option<Arc<str>>,
    /// The key's own budget, which its budget counter is planned from.
    own_budget: Budget,
    /// The first budget column the row holds that the Rust app never enforces, which
    /// `key_budgets` declines.
    pub(super) budget: Option<&'static str>,
    /// The first of the key's own budget columns the row holds, which `BudgetCheck` enforces and
    /// `key_budgets` declines while the budget reservation is on.
    pub(super) checked_budget: Option<&'static str>,
    /// The row maps model names, which `normalize_model` declines.
    pub(super) aliased: bool,
    /// The key's `budget_reset_at`, which the proxy logs as `user_api_key_budget_reset_at`.
    budget_reset_at: Option<IsoDateTime>,
    /// The key's `metadata`, which the proxy logs as `user_api_key_auth_metadata`. It holds only
    /// what [`Metadata`] reads, so no callback settings and no credential.
    metadata: Arc<Map<String, serde_json::Value>>,
}

impl StoredKey for Key {
    fn record(&self) -> &KeyRecord {
        &self.record
    }
}

impl Key {
    pub(crate) fn models(&self) -> &[String] {
        &self.models
    }

    pub(crate) fn reaches_every_route(&self) -> bool {
        self.allowed_routes.is_empty()
    }

    /// Whether the key's `allowed_routes` grant `route`, one the gateway serves.
    pub(crate) fn reaches(&self, route: &str) -> bool {
        self.reaches_every_route() || route_grants::grants(route, &self.allowed_routes)
    }

    pub(crate) fn limits(&self) -> &KeyLimits {
        &self.limits
    }

    pub(crate) fn priority(&self) -> Option<&Arc<str>> {
        self.priority.as_ref()
    }

    pub(crate) fn alias(&self) -> Option<&str> {
        self.alias.as_deref()
    }

    pub(crate) fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub(crate) fn budget(&self) -> Budget {
        self.own_budget
    }

    pub(crate) fn budget_reset_at(&self) -> Option<IsoDateTime> {
        self.budget_reset_at
    }

    pub(crate) fn metadata(&self) -> &Map<String, serde_json::Value> {
        &self.metadata
    }
}

#[cfg(test)]
impl Key {
    pub(crate) fn from_hash(hash: &str, alias: Option<&str>) -> Self {
        Self {
            record: KeyRecord {
                token: Some(KeyHash::new(hash)),
                ..KeyRecord::default()
            },
            models: Arc::from([]),
            allowed_routes: Arc::from([]),
            limits: KeyLimits::default(),
            priority: None,
            alias: alias.map(Arc::from),
            name: None,
            own_budget: Budget::default(),
            budget: None,
            checked_budget: None,
            aliased: false,
            budget_reset_at: None,
            metadata: Arc::default(),
        }
    }

    pub(crate) fn with_budget(self, own_budget: Budget) -> Self {
        Self { own_budget, ..self }
    }

    pub(crate) fn with_limits(self, limits: KeyLimits) -> Self {
        Self { limits, ..self }
    }

    pub(crate) fn with_allowed_routes(self, routes: &[&str]) -> Self {
        Self {
            allowed_routes: routes.iter().map(|route| (*route).to_owned()).collect(),
            ..self
        }
    }

    pub(crate) fn with_name(self, name: &str) -> Self {
        Self {
            name: Some(Arc::from(name)),
            ..self
        }
    }
}

#[cfg(test)]
impl Key {
    /// A key that holds nothing beside its `models`.
    pub(crate) fn listing(models: &[&str]) -> Self {
        Self {
            record: KeyRecord::default(),
            models: models.iter().map(|model| (*model).to_owned()).collect(),
            allowed_routes: Arc::from([]),
            limits: KeyLimits::default(),
            priority: None,
            alias: None,
            name: None,
            own_budget: Budget::default(),
            budget: None,
            checked_budget: None,
            aliased: false,
            budget_reset_at: None,
            metadata: Arc::default(),
        }
    }
}

/// What the key holds beside the fields the core's record carries.
struct Held {
    /// The first column that holds something no host step is asked about.
    unasked: Option<&'static str>,
    budget: Option<&'static str>,
    checked_budget: Option<&'static str>,
    aliased: bool,
}

/// The Rust app honors a key's expiry, its block, its model list, its `allowed_routes`, its
/// `rpm_limit`, `tpm_limit` and `max_parallel_requests`, and the per-model limits in its metadata.
/// Its `key_type` only picks the `allowed_routes` the key was generated with. Its `tpd_limit` only
/// counts a batch, which no Rust route serves. The owner, the team and the project are the
/// core's to ask the host for. Its `max_budget` is checked at read time, and `budget_duration` and
/// `budget_reset_at` only say when Python's reset job zeroes the spend that check reads, so the
/// three are served while the budget reservation is disabled. The other budgets and the aliases
/// are steps the host declines, and every other field that holds something is one no step is
/// asked about. The team, organization and
/// project fields are only filled for a key that names one, and the last group
/// only describes the key or the request that cached it. A field this build does not name, which
/// a newer pod wrote, is not asked about either unless that pod wrote it empty.
fn classify_key_fields(key: &KeyEntry) -> Held {
    let KeyEntry {
        token: _,
        key_name: _,
        key_alias: _,
        spend: _,
        total_spend: _,
        model_spend: _,
        expires: _,
        blocked: _,
        created_at: _,
        created_by: _,
        updated_at: _,
        updated_by: _,
        settings_updated_at: _,
        last_active: _,
        rotation_count: _,
        auto_rotate: _,
        rotation_interval: _,
        last_rotation_at: _,
        key_rotation_at: _,
        team_spend: _,
        team_alias: _,
        team_tpm_limit: _,
        team_rpm_limit: _,
        team_tpd_limit: _,
        team_max_budget: _,
        team_soft_budget: _,
        team_model_max_budget: _,
        team_models: _,
        team_blocked: _,
        team_model_aliases: _,
        team_member: _,
        team_metadata: _,
        team_object_permission_id: _,
        team_member_spend: _,
        team_member_tpm_limit: _,
        team_member_rpm_limit: _,
        organization_alias: _,
        organization_max_budget: _,
        organization_tpm_limit: _,
        organization_rpm_limit: _,
        organization_metadata: _,
        project_alias: _,
        max_parallel_requests: _,
        rpm_limit: _,
        tpm_limit: _,
        tpd_limit: _,
        metadata: _,
        key_type: _,
        allowed_routes: _,
        soft_budget_cooldown,
        models,
        aliases,
        config,
        router_settings,
        user_id: _,
        team_id,
        agent_id,
        project_id: _,
        org_id: _,
        permissions,
        max_budget,
        soft_budget,
        budget_duration,
        budget_reset_at,
        budget_limits,
        budget_fallbacks,
        budget_id,
        model_max_budget,
        allowed_cache_controls,
        allowed_ips,
        access_group_ids,
        object_permission_id,
        allowed_model_region,
        customer_hierarchy,
        end_user_id,
        end_user_max_budget,
        end_user_model_max_budget,
        end_user_model_rpm_limit,
        end_user_model_tpm_limit,
        end_user_object_permission,
        end_user_rpm_limit,
        end_user_tpd_limit,
        end_user_tpm_limit,
        is_session_token,
        jwt_claims,
        litellm_budget_table,
        object_permission,
        project_metadata,
        rpm_limit_per_model,
        team_object_permission,
        tpm_limit_per_model,
        user_max_budget,
        user_model_max_budget,
        user_role,
        user_rpm_limit,
        user_tpm_limit,
        unread,
        api_key: _,
        created_by_user: _,
        key_id: _,
        last_refreshed_at: _,
        parent_otel_span: _,
        request_route: _,
        user: _,
        user_email: _,
        user_spend: _,
    } = key;
    let unread_models = ModelList::read(models) == ModelList::Unread;
    let ui_team = team_id.as_deref() == Some(UI_TEAM);
    let unread = &newer(unread);
    Held {
        unasked: unread_models
            .then_some("models")
            .or_else(|| ui_team.then_some("team_id"))
            .or_else(|| {
                carried![
                    config,
                    router_settings,
                    agent_id,
                    permissions,
                    allowed_cache_controls,
                    allowed_ips,
                    access_group_ids,
                    object_permission_id,
                    allowed_model_region,
                    customer_hierarchy,
                    end_user_id,
                    end_user_max_budget,
                    end_user_model_max_budget,
                    end_user_model_rpm_limit,
                    end_user_model_tpm_limit,
                    end_user_object_permission,
                    end_user_rpm_limit,
                    end_user_tpd_limit,
                    end_user_tpm_limit,
                    is_session_token,
                    jwt_claims,
                    litellm_budget_table,
                    object_permission,
                    project_metadata,
                    rpm_limit_per_model,
                    team_object_permission,
                    tpm_limit_per_model,
                    user_max_budget,
                    user_model_max_budget,
                    user_role,
                    user_rpm_limit,
                    user_tpm_limit,
                    unread,
                ]
            }),
        budget: carried![
            soft_budget_cooldown,
            soft_budget,
            budget_limits,
            budget_fallbacks,
            budget_id,
            model_max_budget,
        ],
        checked_budget: carried![max_budget, budget_duration, budget_reset_at],
        aliased: aliases.is_carried(),
    }
}

/// When the key stops answering. Python writes the time with an offset, and reads one written
/// without as UTC.
fn expiry(text: &str) -> Result<Timestamp, &'static str> {
    text.parse::<Timestamp>()
        .or_else(|_| {
            text.parse::<DateTime>()
                .and_then(|at| at.to_zoned(TimeZone::UTC))
                .map(|at| at.timestamp())
        })
        .map_err(|_| "expires")
}

/// `key` as the core takes it. `Err` names a field that holds something no host step is asked
/// about. A blocked key is the core's to deny, whatever else it holds.
pub(super) fn read(key: &KeyEntry) -> Result<Keyed<Key>, &'static str> {
    let blocked = key.blocked == Some(true);
    let Held {
        unasked,
        budget,
        checked_budget,
        aliased,
    } = classify_key_fields(key);
    let metadata = Metadata::read_for_key(&key.metadata);
    let unread = metadata.is_none().then_some("metadata");
    if let Some(field) = unasked.or(unread).filter(|_| !blocked) {
        return Err(field);
    }
    let logged_metadata = metadata
        .as_ref()
        .map_or_else(Map::new, |_| metadata::to_logged_json(&key.metadata));
    let metadata = metadata.unwrap_or_default();
    let expires = key.expires.as_deref().map(expiry).transpose()?;
    let record = KeyRecord {
        token: Some(KeyHash::new(key.token.clone().ok_or("token")?)),
        blocked,
        expires,
        is_proxy_admin: false,
        user_id: key.user_id.clone(),
        team_id: key.team_id.clone(),
        team_object_permission_id: key.team_object_permission_id.clone(),
        org_id: key.org_id.clone(),
        project_id: key.project_id.clone(),
        last_refreshed_at: None,
    };
    Ok(Keyed {
        record: record.clone(),
        row: Key {
            record,
            models: Arc::from(key.models.as_slice()),
            allowed_routes: Arc::from(key.allowed_routes.as_deref().unwrap_or_default()),
            limits: KeyLimits {
                rpm: key.rpm_limit,
                tpm: key.tpm_limit,
                max_parallel_requests: key.max_parallel_requests,
                model_rpm: ModelLimits::new(metadata.model_rpm_limit),
                model_tpm: ModelLimits::new(metadata.model_tpm_limit),
            },
            priority: metadata.priority.map(Arc::from),
            alias: key.key_alias.as_deref().map(Arc::from),
            name: key.key_name.as_deref().map(Arc::from),
            own_budget: Budget {
                max: key.max_budget,
                spend: key.spend,
            },
            budget,
            checked_budget,
            aliased,
            budget_reset_at: key.budget_reset_at,
            metadata: Arc::new(logged_metadata),
        },
    })
}

#[cfg(test)]
mod tests {
    use litellm_python_compat::json;
    use litellm_redis_store::FromValue;
    use rstest::rstest;
    use serde_json::{Value as Fields, json};

    use super::*;

    /// `UserAPIKeyAuth.model_dump(mode="json")` of a key `/key/generate` made with no parameters.
    const CACHED: &str = r#"{
            "access_group_ids": [], "agent_id": null, "aliases": {}, "allowed_cache_controls": [],
            "allowed_model_region": null, "allowed_routes": [], "api_key": null, "auto_rotate": false,
            "blocked": null, "budget_duration": null, "budget_fallbacks": {}, "budget_id": null,
            "budget_limits": null, "budget_reset_at": null, "config": {},
            "created_at": "2026-11-19T10:00:00.123000Z", "created_by": "default_user_id",
            "created_by_user": null, "customer_hierarchy": null, "end_user_id": null,
            "end_user_max_budget": null, "end_user_model_max_budget": null,
            "end_user_model_rpm_limit": null, "end_user_model_tpm_limit": null,
            "end_user_object_permission": null, "end_user_rpm_limit": null, "end_user_tpd_limit": null,
            "end_user_tpm_limit": null, "expires": null, "is_session_token": false, "jwt_claims": null,
            "key_alias": null, "key_id": null, "key_name": "sk-...-key", "key_rotation_at": null,
            "key_type": "default", "last_active": null, "last_refreshed_at": 1763546400.5,
            "last_rotation_at": null, "litellm_budget_table": null, "max_budget": null,
            "max_parallel_requests": null, "metadata": {}, "model_max_budget": {}, "model_spend": {},
            "models": [], "object_permission": null, "object_permission_id": null, "org_id": null,
            "organization_alias": null, "organization_max_budget": null, "organization_metadata": null,
            "organization_rpm_limit": null, "organization_tpm_limit": null, "parent_otel_span": null,
            "permissions": {}, "project_alias": null, "project_id": null, "project_metadata": null,
            "request_route": null, "rotation_count": 0, "rotation_interval": null,
            "router_settings": {}, "rpm_limit": null, "rpm_limit_per_model": null,
            "settings_updated_at": null, "soft_budget": null, "soft_budget_cooldown": false,
            "spend": 0.0, "team_alias": null, "team_blocked": false, "team_id": null,
            "team_max_budget": null, "team_member": null, "team_member_rpm_limit": null,
            "team_member_spend": null, "team_member_tpm_limit": null, "team_metadata": null,
            "team_model_aliases": null, "team_model_max_budget": null, "team_models": [],
            "team_object_permission": null, "team_object_permission_id": null,
            "team_rpm_limit": null, "team_soft_budget": null, "team_spend": null,
            "team_tpd_limit": null, "team_tpm_limit": null,
            "token": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "total_spend": 0.0,
            "tpd_limit": null, "tpm_limit": null, "tpm_limit_per_model": null,
            "updated_at": "2026-11-19T10:00:00.123000Z", "updated_by": "default_user_id", "user": null,
            "user_email": null, "user_id": null, "user_max_budget": null,
            "user_model_max_budget": null, "user_role": null, "user_rpm_limit": null,
            "user_spend": null, "user_tpm_limit": null
    }"#;

    /// The cached key with `change` set on it.
    fn cached(change: Fields) -> KeyEntry {
        let mut entry: Fields = serde_json::from_str(CACHED).unwrap();
        entry
            .as_object_mut()
            .unwrap()
            .extend(change.as_object().unwrap().clone());
        KeyEntry::from_value(&json::loads(&entry.to_string()).unwrap()).unwrap()
    }

    #[rstest]
    fn a_key_python_cached_as_generated_is_read() {
        let key = read(&cached(json!({}))).unwrap();

        assert_eq!(
            (
                key.row.record == key.record,
                key.record.token,
                key.record.blocked,
                key.record.expires,
                key.row.models.clone(),
                key.row.limits.clone(),
                key.row.priority.clone(),
                key.row.budget,
                key.row.aliased,
            ),
            (
                true,
                Some(KeyHash::new("a".repeat(64))),
                false,
                None,
                Arc::from([]),
                KeyLimits::default(),
                None,
                None,
                false,
            )
        );
    }

    #[rstest]
    #[case::as_generated(json!({}), 0.0, json!({}))]
    #[case::with_spend_and_limits(
        json!({"spend": 1.25, "metadata": {"priority": "prod", "model_rpm_limit": {"claude": 2}}}),
        1.25,
        json!({"priority": "prod", "model_rpm_limit": {"claude": 2}})
    )]
    fn what_the_proxy_logs_of_a_key_is_read_in_the_order_it_was_written(
        #[case] change: Fields,
        #[case] spend: f64,
        #[case] metadata: Fields,
    ) {
        let key = read(&cached(change)).unwrap();

        assert_eq!(
            (
                key.row.budget().spend,
                key.row.budget().max,
                key.row.budget_reset_at(),
                serde_json::to_string(key.row.metadata()).unwrap(),
            ),
            (spend, None, None, metadata.to_string())
        );
    }

    #[rstest]
    #[case::a_service_account(json!({"service_account_id": "ci"}))]
    #[case::a_key_registered_for_a_jwt(json!({"auto_registered": true, "jwt_claim_field": "sub", "jwt_claim_value": "s"}))]
    #[case::a_key_created_by_an_app(json!({"created_via": "app", "moyai_url": "https://app.example", "connected_by": null}))]
    #[case::a_label_beside_a_limit(json!({"service_account_id": {"a": [1]}, "model_rpm_limit": {"claude": 2}}))]
    fn a_label_litellm_wrote_on_a_key_is_logged_and_read_for_nothing(#[case] metadata: Fields) {
        let key = read(&cached(json!({ "metadata": metadata }))).unwrap();

        assert_eq!(
            Fields::Object(key.row.metadata().clone()).to_string(),
            metadata.to_string()
        );
    }

    #[rstest]
    #[case::a_label_of_the_callers_own(json!({"service_account_id": "ci", "owner": "me"}))]
    #[case::a_key_that_must_reset_its_password(json!({"password_reset_required": true}))]
    #[case::pass_through_routes(json!({"service_account_id": "ci", "allowed_passthrough_routes": ["/v1/messages"]}))]
    fn any_other_metadata_is_no_label(#[case] metadata: Fields) {
        assert_eq!(
            read(&cached(json!({ "metadata": metadata }))).err(),
            Some("metadata")
        );
    }

    #[rstest]
    #[case::none(json!({"allowed_routes": null}), true, true)]
    #[case::an_empty_list(json!({"allowed_routes": []}), true, true)]
    #[case::the_route(json!({"allowed_routes": ["/v1/messages"]}), false, true)]
    #[case::a_group_without_it(json!({"allowed_routes": ["management_routes"]}), false, false)]
    fn a_key_reaches_the_routes_it_lists_and_every_route_when_it_lists_none(
        #[case] change: Fields,
        #[case] every_route: bool,
        #[case] messages: bool,
    ) {
        let key = read(&cached(change)).unwrap().row;

        assert_eq!(
            (key.reaches_every_route(), key.reaches("/v1/messages")),
            (every_route, messages)
        );
    }

    #[rstest]
    fn a_blocked_key_keeps_none_of_the_metadata_it_was_not_read_through() {
        let key = read(&cached(json!({
            "blocked": true,
            "metadata": {"logging": [{"callback_vars": {"secret": "sk-1"}}]}
        })))
        .unwrap();

        assert!(key.row.metadata().is_empty());
    }

    #[rstest]
    #[case::api_key(json!({"api_key": "hashed"}))]
    #[case::key_id(json!({"key_id": "id"}))]
    #[case::last_refreshed_at(json!({"last_refreshed_at": 1.5}))]
    #[case::request_route(json!({"request_route": "/v1/messages"}))]
    #[case::user(json!({"user": {"user_id": "u"}}))]
    #[case::created_by_user(json!({"created_by_user": {"user_id": "u"}}))]
    #[case::user_email(json!({"user_email": "a@b.c"}))]
    #[case::user_spend(json!({"user_spend": 1.0}))]
    #[case::a_field_this_build_does_not_name_left_empty(json!({"future_limit": null}))]
    #[case::key_type(json!({"key_type": "management"}))]
    fn a_field_that_only_describes_the_key_or_holds_nothing_is_no_reason_to_decline(
        #[case] change: Fields,
    ) {
        assert!(read(&cached(change)).is_ok());
    }

    #[rstest]
    #[case::allowed_model_region(json!({"allowed_model_region": "eu"}), "allowed_model_region")]
    #[case::customer_hierarchy(json!({"customer_hierarchy": {"a": 1}}), "customer_hierarchy")]
    #[case::end_user_id(json!({"end_user_id": "e"}), "end_user_id")]
    #[case::end_user_max_budget(json!({"end_user_max_budget": 1.0}), "end_user_max_budget")]
    #[case::end_user_model_max_budget(json!({"end_user_model_max_budget": {"m": 1}}), "end_user_model_max_budget")]
    #[case::end_user_model_rpm_limit(json!({"end_user_model_rpm_limit": {"m": 1}}), "end_user_model_rpm_limit")]
    #[case::end_user_model_tpm_limit(json!({"end_user_model_tpm_limit": {"m": 1}}), "end_user_model_tpm_limit")]
    #[case::end_user_object_permission(json!({"end_user_object_permission": {"object_permission_id": "p"}}), "end_user_object_permission")]
    #[case::end_user_rpm_limit(json!({"end_user_rpm_limit": 1}), "end_user_rpm_limit")]
    #[case::end_user_tpd_limit(json!({"end_user_tpd_limit": 1}), "end_user_tpd_limit")]
    #[case::end_user_tpm_limit(json!({"end_user_tpm_limit": 1}), "end_user_tpm_limit")]
    #[case::is_session_token(json!({"is_session_token": true}), "is_session_token")]
    #[case::jwt_claims(json!({"jwt_claims": {"sub": "s"}}), "jwt_claims")]
    #[case::litellm_budget_table(json!({"litellm_budget_table": {"max_budget": 1}}), "litellm_budget_table")]
    #[case::object_permission(json!({"object_permission": {"object_permission_id": "p"}}), "object_permission")]
    #[case::project_metadata(json!({"project_metadata": {"a": 1}}), "project_metadata")]
    #[case::rpm_limit_per_model(json!({"rpm_limit_per_model": {"m": 1}}), "rpm_limit_per_model")]
    #[case::team_object_permission(json!({"team_object_permission": {"object_permission_id": "p"}}), "team_object_permission")]
    #[case::tpm_limit_per_model(json!({"tpm_limit_per_model": {"m": 1}}), "tpm_limit_per_model")]
    #[case::user_max_budget(json!({"user_max_budget": 1.0}), "user_max_budget")]
    #[case::user_model_max_budget(json!({"user_model_max_budget": {"m": 1}}), "user_model_max_budget")]
    #[case::user_role(json!({"user_role": "internal_user"}), "user_role")]
    #[case::user_rpm_limit(json!({"user_rpm_limit": 1}), "user_rpm_limit")]
    #[case::user_tpm_limit(json!({"user_tpm_limit": 1}), "user_tpm_limit")]
    #[case::a_field_this_build_does_not_name(json!({"future_limit": 1}), "unread")]
    #[case::a_key_ip_allowlist(json!({"allowed_ips": ["2001:db8::/32"]}), "allowed_ips")]
    fn an_auth_field_the_rust_app_does_not_honor_is_named(
        #[case] change: Fields,
        #[case] field: &str,
    ) {
        assert_eq!(read(&cached(change)).err(), Some(field));
    }

    #[rstest]
    #[case::a_max_budget_alone(json!({"max_budget": 5.0}), None, Some("max_budget"))]
    #[case::a_budget_of_zero(json!({"max_budget": 0.0}), None, Some("max_budget"))]
    #[case::a_budget_reset(json!({"max_budget": 5.0, "budget_duration": "30d"}), None, Some("max_budget"))]
    #[case::a_reset_alone(json!({"budget_duration": "30d"}), None, Some("budget_duration"))]
    #[case::a_reset_time_alone(json!({"budget_reset_at": "2100-01-01T00:00:00Z"}), None, Some("budget_reset_at"))]
    #[case::a_soft_budget(json!({"max_budget": 5.0, "soft_budget": 4.0}), Some("soft_budget"), Some("max_budget"))]
    #[case::a_soft_budget_alert_cooldown(json!({"max_budget": 5.0, "soft_budget_cooldown": true}), Some("soft_budget_cooldown"), Some("max_budget"))]
    #[case::a_budget_window(json!({"max_budget": 5.0, "budget_limits": [{"budget_duration": "1d", "max_budget": 1.0}]}), Some("budget_limits"), Some("max_budget"))]
    #[case::a_budget_fallback(json!({"max_budget": 5.0, "budget_fallbacks": {"claude": ["haiku"]}}), Some("budget_fallbacks"), Some("max_budget"))]
    #[case::a_budget_row(json!({"budget_id": "budget"}), Some("budget_id"), None)]
    #[case::a_per_model_budget(json!({"max_budget": 5.0, "model_max_budget": {"claude": {"budget_limit": 1.0}}}), Some("model_max_budget"), Some("max_budget"))]
    fn only_a_keys_own_budget_is_one_the_read_time_check_enforces(
        #[case] change: Fields,
        #[case] declined: Option<&str>,
        #[case] checked: Option<&str>,
    ) {
        let key = read(&cached(change)).unwrap();

        assert_eq!(
            (key.row.budget, key.row.checked_budget),
            (declined, checked)
        );
    }

    #[rstest]
    #[case::tags(json!({"tags": ["paid"]}))]
    #[case::a_temporary_budget_increase(json!({"temp_budget_increase": 5.0, "temp_budget_expiry": "2100-01-01T00:00:00Z"}))]
    #[case::throttling_once_over_budget(json!({"throttle_on_budget_exceeded": true}))]
    fn a_budget_feature_in_the_metadata_beside_a_max_budget_is_named_as_the_metadata(
        #[case] metadata: Fields,
    ) {
        assert_eq!(
            read(&cached(json!({"max_budget": 5.0, "metadata": metadata}))).err(),
            Some("metadata")
        );
    }

    #[rstest]
    #[case::with_an_offset("2100-01-01T09:00:00+09:00")]
    #[case::as_utc("2100-01-01T00:00:00Z")]
    #[case::with_no_offset("2100-01-01T00:00:00")]
    fn an_expiry_is_read_as_python_wrote_it(#[case] expires: &str) {
        let key = read(&cached(json!({"expires": expires}))).unwrap();

        assert_eq!(
            key.record.expires,
            Some("2100-01-01T00:00:00Z".parse().unwrap())
        );
    }

    #[rstest]
    fn an_expiry_that_is_no_time_declines() {
        assert_eq!(
            read(&cached(json!({"expires": "tomorrow"}))).err(),
            Some("expires")
        );
    }
}
