//! Alert routes, silences, dedup state, channels and the delivery log (design §8.22.3).
//!
//! `alert_deliveries` has no column that can hold a message body or a secret: a delivery is the
//! alert type and key, the channel, the template name, a hash of a mail recipient and how the
//! attempt ended.

use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::alerting::{
    AlertPattern, AlertRoute, AlertType, BudgetScope, Level, RouteScope, Silence,
};
use litellm_domain::ids::{
    ApiKeyId, ChannelId, CredentialId, DeploymentId, IntegrationId, OperationId, OrgId, RequestId,
    TeamId,
};
use litellm_ports::alerting::{
    AlertAdminExtraRepo, AlertAdminRepo, AlertDelivery, AlertRepo, AlertStateRow, ChannelKind,
    ChannelRow, ConsumerLag, CoreChannelRepo, DetectorSetting, EmailEventRow, EmailEventSettings,
    EmailEventSettingsStore, FailedJob, FailedJobs, HangingOperation, HangingRepo, HistoryRow,
    ProblemCursor, ProblemCursors, ProblemState, RecipientRepo, StoredRoute, StoredSilence,
};
use litellm_ports::integration::RepoError;
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::AuditEntry;
use serde_json::Value;
use sqlx::PgPool;

use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::integrations::{Boxed, repo_db};
use crate::memories::reach_params;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit, write_audit_details};

const ANY_TYPE: &str = "*";

pub struct PgAlerts {
    pool: PgPool,
}

impl PgAlerts {
    pub fn new(pools: &PgPools) -> PgAlerts {
        PgAlerts {
            pool: pools.jobs().clone(),
        }
    }
}

fn level_of(name: &str) -> Option<Level> {
    match name {
        "low" => Some(Level::Low),
        "medium" => Some(Level::Medium),
        "high" => Some(Level::High),
        _ => None,
    }
}

fn pattern_of(name: &str) -> Option<AlertPattern> {
    if name == ANY_TYPE {
        return Some(AlertPattern::Any);
    }
    name.parse::<AlertType>().ok().map(AlertPattern::Type)
}

fn scope_of(
    kind: &str,
    id: Option<uuid::Uuid>,
    team_org: Option<uuid::Uuid>,
) -> Option<RouteScope> {
    match (kind, id) {
        ("global", None) => Some(RouteScope::Global),
        ("org", Some(org)) => Some(RouteScope::Org(OrgId::new(from_uuid(org)))),
        ("team", Some(team)) => Some(RouteScope::Team {
            org: OrgId::new(from_uuid(team_org?)),
            team: TeamId::new(from_uuid(team)),
        }),
        _ => None,
    }
}

/// `{"alert_type": "<name>" | "*", "scope": {"type": "global" | "org" | "team", "org_id": …,
/// "team_id": …}, "filter": "<cel>"}`; a matcher with no scope covers every scope.
fn silence_of(matcher: &Value, starts_at: Timestamp, ends_at: Timestamp) -> Option<Silence> {
    let pattern = pattern_of(
        matcher
            .get("alert_type")
            .and_then(Value::as_str)
            .unwrap_or(ANY_TYPE),
    )?;
    let scope = match matcher.get("scope") {
        None | Some(Value::Null) => RouteScope::Global,
        Some(scope) => {
            let id = |key: &str| scope.get(key).and_then(Value::as_str);
            match scope.get("type").and_then(Value::as_str)? {
                "global" => RouteScope::Global,
                "org" => RouteScope::Org(id("org_id")?.parse().ok()?),
                "team" => RouteScope::Team {
                    org: id("org_id")?.parse().ok()?,
                    team: id("team_id")?.parse().ok()?,
                },
                _ => return None,
            }
        }
    };
    Some(Silence {
        pattern,
        scope,
        filter: matcher
            .get("filter")
            .and_then(Value::as_str)
            .map(str::to_owned),
        starts_at,
        ends_at,
    })
}

impl AlertRepo for PgAlerts {
    fn routes(&self) -> Boxed<'_, Result<Vec<AlertRoute>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT r.alert_type, r.scope_type, r.scope_id, t.org_id AS "team_org?",
                          r.min_level, r.channel_id, r.filter_cel, r.digest_interval_s, r.enabled
                     FROM alert_routes r
                     LEFT JOIN teams t ON r.scope_type = 'team' AND t.id = r.scope_id
                    ORDER BY r.id"#
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            let mut routes = Vec::with_capacity(rows.len());
            for row in rows {
                let parsed = (
                    pattern_of(&row.alert_type),
                    scope_of(&row.scope_type, row.scope_id, row.team_org),
                    level_of(&row.min_level),
                );
                let (Some(pattern), Some(scope), Some(min_level)) = parsed else {
                    tracing::warn!(channel = %from_uuid(row.channel_id), "alert route is unreadable and is skipped");
                    continue;
                };
                routes.push(AlertRoute {
                    pattern,
                    scope,
                    min_level,
                    channel: ChannelId::new(from_uuid(row.channel_id)),
                    filter: row.filter_cel,
                    enabled: row.enabled,
                    digest_interval: row
                        .digest_interval_s
                        .and_then(|s| u64::try_from(s).ok())
                        .map(Duration::from_secs),
                });
            }
            Ok(routes)
        })
    }

    fn silences(&self, now: Timestamp) -> Boxed<'_, Result<Vec<Silence>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT matcher,
                          (extract(epoch FROM starts_at) * 1000000)::bigint AS "starts!",
                          (extract(epoch FROM ends_at) * 1000000)::bigint AS "ends!"
                     FROM alert_silences
                    WHERE starts_at <= timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                      AND ends_at > timestamptz 'epoch' + $1::bigint * interval '1 microsecond'"#,
                ts_to_micros(now)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            let mut silences = Vec::with_capacity(rows.len());
            for row in rows {
                let (starts, ends) = (
                    ts_from_micros(row.starts).map_err(repo_db)?,
                    ts_from_micros(row.ends).map_err(repo_db)?,
                );
                match silence_of(&row.matcher, starts, ends) {
                    Some(silence) => silences.push(silence),
                    None => tracing::warn!("alert silence is unreadable and is skipped"),
                }
            }
            Ok(silences)
        })
    }

    fn touch_state<'a>(
        &'a self,
        alert_type: AlertType,
        dedup_key: &'a str,
        now: Timestamp,
        window: Duration,
    ) -> Boxed<'a, Result<AlertStateRow, RepoError>> {
        Box::pin(async move {
            let row = sqlx::query!(
                r#"WITH t AS (SELECT timestamptz 'epoch' + $3::bigint * interval '1 microsecond' AS at)
                   INSERT INTO alert_state AS s (alert_type, dedup_key, first_sent_at, last_sent_at, count)
                   SELECT $1, $2, t.at, t.at, 1 FROM t
                   ON CONFLICT (alert_type, dedup_key) DO UPDATE SET
                     count = CASE WHEN s.first_sent_at + $4::bigint * interval '1 microsecond'
                                       <= (SELECT at FROM t) THEN 1 ELSE s.count + 1 END,
                     first_sent_at = CASE WHEN s.first_sent_at + $4::bigint * interval '1 microsecond'
                                       <= (SELECT at FROM t) THEN (SELECT at FROM t) ELSE s.first_sent_at END,
                     last_sent_at = GREATEST(s.last_sent_at, (SELECT at FROM t))
                   RETURNING (extract(epoch FROM first_sent_at) * 1000000)::bigint AS "first!",
                             (extract(epoch FROM last_sent_at) * 1000000)::bigint AS "last!",
                             count AS "count!""#,
                alert_type.name(),
                dedup_key,
                ts_to_micros(now),
                duration_to_micros(window).map_err(repo_db)?
            )
            .fetch_one(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(AlertStateRow {
                first_sent_at: ts_from_micros(row.first).map_err(repo_db)?,
                last_sent_at: ts_from_micros(row.last).map_err(repo_db)?,
                count: u32::try_from(row.count).unwrap_or(u32::MAX),
            })
        })
    }

    fn channel(&self, id: ChannelId) -> Boxed<'_, Result<Option<ChannelRow>, RepoError>> {
        Box::pin(async move {
            let row = sqlx::query!(
                "SELECT kind, owner_org, config, credential_id, status
                   FROM alert_channels WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(row.and_then(|row| {
                Some(ChannelRow {
                    id,
                    kind: ChannelKind::resolve(&row.kind)?,
                    owner_org: row.owner_org.map(|org| OrgId::new(from_uuid(org))),
                    config: row.config,
                    credential: row
                        .credential_id
                        .map(|credential| CredentialId::new(from_uuid(credential))),
                    active: row.status == "active",
                })
            }))
        })
    }

    fn record_delivery<'a>(
        &'a self,
        delivery: &'a AlertDelivery,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO alert_deliveries
                   (id, alert_type, dedup_key, channel_id, recipient_sha256, template, result, attempted_at)
                 VALUES (gen_random_uuid(), $1, $2, $3, $4, $5, $6,
                         timestamptz 'epoch' + $7::bigint * interval '1 microsecond')",
                delivery.alert_type.name(),
                delivery.dedup_key,
                to_uuid(delivery.channel.ulid()),
                delivery.recipient_sha256,
                delivery.template,
                delivery.result,
                ts_to_micros(delivery.at)
            )
            .execute(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(())
        })
    }
}

impl RecipientRepo for PgAlerts {
    fn recipients<'a>(
        &'a self,
        scope: &'a BudgetScope,
        limit: usize,
    ) -> Boxed<'a, Result<Vec<String>, RepoError>> {
        Box::pin(async move {
            let limit = i64::try_from(limit).map_err(repo_db)?;
            sqlx::query_scalar!(
                "SELECT email FROM alert_recipients
                  WHERE scope_kind = $1 AND scope_id = $2
                  ORDER BY email LIMIT $3",
                scope.kind,
                scope.id,
                limit
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)
        })
    }

    fn key_owner(&self, key: ApiKeyId) -> Boxed<'_, Result<Option<String>, RepoError>> {
        Box::pin(async move {
            sqlx::query_scalar!(
                "SELECT u.email FROM api_keys k JOIN users u ON u.id = k.owner_user_id
                  WHERE k.id = $1 AND u.status = 'active'",
                to_uuid(key.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(repo_db)
        })
    }
}

fn level_rank(level: Level) -> i32 {
    match level {
        Level::Low => 0,
        Level::Medium => 1,
        Level::High => 2,
    }
}

impl CoreChannelRepo for PgAlerts {
    fn core_channels(&self, level: Level) -> Boxed<'_, Result<Vec<ChannelId>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query_scalar!(
                r#"WITH core AS (
                     SELECT id FROM alert_channels
                      WHERE owner_org IS NULL AND status = 'active'
                        AND kind IN ('slack', 'teams', 'webhook', 'smtp')),
                   routed AS (
                     SELECT DISTINCT c.id FROM core c
                       JOIN alert_routes r ON r.channel_id = c.id AND r.enabled
                        AND r.scope_type = 'global'
                        AND (CASE r.min_level WHEN 'low' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END) <= $1)
                   SELECT id AS "id!" FROM routed
                   UNION ALL
                   SELECT id AS "id!" FROM core WHERE NOT EXISTS (SELECT 1 FROM routed)
                   ORDER BY 1"#,
                level_rank(level)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .map(|id| ChannelId::new(from_uuid(id)))
                .collect())
        })
    }
}

impl EmailEventSettings for PgAlerts {
    fn enabled<'a>(
        &'a self,
        org: Option<OrgId>,
        event: &'a str,
    ) -> Boxed<'a, Result<bool, RepoError>> {
        Box::pin(async move {
            let row = sqlx::query_scalar!(
                "SELECT enabled FROM email_event_settings
                  WHERE event = $2 AND (org_id = $1 OR org_id IS NULL)
                  ORDER BY (org_id IS NULL) LIMIT 1",
                org.map(|org| to_uuid(org.ulid())),
                event
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(row.unwrap_or(true))
        })
    }
}

impl EmailEventSettingsStore for PgAlerts {
    fn set<'a>(
        &'a self,
        org: Option<OrgId>,
        event: &'a str,
        enabled: bool,
        template: Option<&'a str>,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO email_event_settings (org_id, event, enabled, template)
                 VALUES ($1, $2, $3, $4)
                 ON CONFLICT (org_id, event) DO UPDATE
                   SET enabled = EXCLUDED.enabled, template = EXCLUDED.template",
                org.map(|org| to_uuid(org.ulid())),
                event,
                enabled,
                template
            )
            .execute(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(())
        })
    }

    fn reset(&self, org: Option<OrgId>) -> Boxed<'_, Result<(), RepoError>> {
        Box::pin(async move {
            sqlx::query!(
                "DELETE FROM email_event_settings WHERE org_id IS NOT DISTINCT FROM $1",
                org.map(|org| to_uuid(org.ulid()))
            )
            .execute(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(())
        })
    }
}

impl HangingRepo for PgAlerts {
    fn hanging(
        &self,
        cutoff: Timestamp,
        limit: usize,
    ) -> Boxed<'_, Result<Vec<HangingOperation>, RepoError>> {
        Box::pin(async move {
            let limit = i64::try_from(limit).map_err(repo_db)?;
            let rows = sqlx::query!(
                r#"SELECT id, org_id, deployment_id, request_id,
                          (extract(epoch FROM dispatched_at) * 1000000)::bigint AS "at!"
                     FROM billing_operations
                    WHERE state = 'dispatched' AND NOT realtime
                      AND dispatched_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                    ORDER BY dispatched_at
                    LIMIT $2"#,
                ts_to_micros(cutoff),
                limit
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            rows.into_iter()
                .map(|row| {
                    Ok(HangingOperation {
                        operation: OperationId::new(from_uuid(row.id)),
                        org: OrgId::new(from_uuid(row.org_id)),
                        deployment: row.deployment_id.map(|id| DeploymentId::new(from_uuid(id))),
                        request_id: RequestId::from_ulid(from_uuid(row.request_id)).to_string(),
                        dispatched_at: ts_from_micros(row.at).map_err(repo_db)?,
                    })
                })
                .collect()
        })
    }
}

impl ConsumerLag for PgAlerts {
    fn oldest_pending<'a>(
        &'a self,
        consumer: &'a str,
    ) -> Boxed<'a, Result<Option<Timestamp>, RepoError>> {
        Box::pin(async move {
            let at = sqlx::query_scalar!(
                r#"SELECT (extract(epoch FROM l.sequenced_at) * 1000000)::bigint AS "at!"
                     FROM integrations i
                     JOIN integration_cursors c ON c.integration_id = i.id
                     JOIN event_log l ON l.seq > c.cursor_seq
                    WHERE i.kind = 'internal' AND i.config->>'consumer' = $1
                    ORDER BY l.seq
                    LIMIT 1"#,
                consumer
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(repo_db)?;
            at.map(|at| ts_from_micros(at).map_err(repo_db)).transpose()
        })
    }
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Low => "low",
        Level::Medium => "medium",
        Level::High => "high",
    }
}

fn pattern_name(pattern: AlertPattern) -> &'static str {
    match pattern {
        AlertPattern::Any => ANY_TYPE,
        AlertPattern::Type(t) => t.name(),
    }
}

fn scope_columns(scope: &RouteScope) -> (&'static str, Option<uuid::Uuid>) {
    match scope {
        RouteScope::Global => ("global", None),
        RouteScope::Org(org) => ("org", Some(to_uuid(org.ulid()))),
        RouteScope::Team { team, .. } => ("team", Some(to_uuid(team.ulid()))),
    }
}

fn scope_owner(scope: &RouteScope) -> (Option<OrgId>, Option<TeamId>) {
    match scope {
        RouteScope::Global => (None, None),
        RouteScope::Org(org) => (Some(*org), None),
        RouteScope::Team { org, team } => (Some(*org), Some(*team)),
    }
}

fn matcher_of(silence: &Silence) -> Value {
    let scope = match &silence.scope {
        RouteScope::Global => serde_json::json!({ "type": "global" }),
        RouteScope::Org(org) => serde_json::json!({ "type": "org", "org_id": org.to_string() }),
        RouteScope::Team { org, team } => serde_json::json!({
            "type": "team", "org_id": org.to_string(), "team_id": team.to_string()
        }),
    };
    let mut matcher = serde_json::json!({
        "alert_type": pattern_name(silence.pattern),
        "scope": scope,
    });
    if let (Some(filter), Some(object)) = (&silence.filter, matcher.as_object_mut()) {
        object.insert("filter".to_owned(), Value::String(filter.clone()));
    }
    matcher
}

impl AlertAdminRepo for PgAlerts {
    fn create_channel<'a>(
        &'a self,
        audit: &'a AuditEntry,
        row: &'a ChannelRow,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            sqlx::query!(
                "INSERT INTO alert_channels (id, kind, owner_org, config, credential_id)
                 VALUES ($1, $2, $3, $4, $5)",
                to_uuid(row.id.ulid()),
                row.kind.name(),
                row.owner_org.map(|org| to_uuid(org.ulid())),
                row.config,
                row.credential.map(|c| to_uuid(c.ulid()))
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_channel.create",
                    target_kind: "alert_channel",
                    target_id: row.id.to_string(),
                    org: row.owner_org,
                    team: None,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn channels(
        &self,
        reach: &AdminReach,
    ) -> Boxed<'_, Result<Vec<ChannelRow>, RepoError>> {
        let (all, orgs) = reach_params(reach);
        Box::pin(async move {
            let rows = sqlx::query!(
                "SELECT id, kind, owner_org, config, credential_id, status
                   FROM alert_channels WHERE $1 OR owner_org = ANY($2) ORDER BY id",
                all,
                &orgs
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .filter_map(|row| {
                    Some(ChannelRow {
                        id: ChannelId::new(from_uuid(row.id)),
                        kind: ChannelKind::resolve(&row.kind)?,
                        owner_org: row.owner_org.map(|org| OrgId::new(from_uuid(org))),
                        config: row.config,
                        credential: row
                            .credential_id
                            .map(|credential| CredentialId::new(from_uuid(credential))),
                        active: row.status == "active",
                    })
                })
                .collect())
        })
    }

    fn delete_channel<'a>(
        &'a self,
        audit: &'a AuditEntry,
        row: &'a ChannelRow,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            let removed = sqlx::query!(
                "DELETE FROM alert_channels WHERE id = $1",
                to_uuid(row.id.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?
            .rows_affected();
            if removed == 0 {
                return Err(RepoError::NotFound);
            }
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_channel.delete",
                    target_kind: "alert_channel",
                    target_id: row.id.to_string(),
                    org: row.owner_org,
                    team: None,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn create_route<'a>(
        &'a self,
        audit: &'a AuditEntry,
        stored: &'a StoredRoute,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let route = &stored.route;
            let (scope_type, scope_id) = scope_columns(&route.scope);
            let digest = route
                .digest_interval
                .map(|d| i32::try_from(d.as_secs()))
                .transpose()
                .map_err(repo_db)?;
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            sqlx::query!(
                "INSERT INTO alert_routes
                   (id, alert_type, scope_type, scope_id, min_level, channel_id, filter_cel,
                    digest_interval_s, enabled)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
                to_uuid(stored.id),
                pattern_name(route.pattern),
                scope_type,
                scope_id,
                level_name(route.min_level),
                to_uuid(route.channel.ulid()),
                route.filter,
                digest,
                route.enabled
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
            let (org, team) = scope_owner(&route.scope);
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_route.create",
                    target_kind: "alert_route",
                    target_id: stored.id.to_string(),
                    org,
                    team,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn stored_routes(
        &self,
        reach: &AdminReach,
    ) -> Boxed<'_, Result<Vec<StoredRoute>, RepoError>> {
        let (all, orgs) = reach_params(reach);
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT r.id, r.alert_type, r.scope_type, r.scope_id, t.org_id AS "team_org?",
                          r.min_level, r.channel_id, r.filter_cel, r.digest_interval_s, r.enabled
                     FROM alert_routes r
                     LEFT JOIN teams t ON r.scope_type = 'team' AND t.id = r.scope_id
                    WHERE $1 OR (r.scope_type = 'org' AND r.scope_id = ANY($2))
                       OR (r.scope_type = 'team' AND t.org_id = ANY($2))
                    ORDER BY r.id"#,
                all,
                &orgs
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .filter_map(|row| {
                    Some(StoredRoute {
                        id: from_uuid(row.id),
                        route: AlertRoute {
                            pattern: pattern_of(&row.alert_type)?,
                            scope: scope_of(&row.scope_type, row.scope_id, row.team_org)?,
                            min_level: level_of(&row.min_level)?,
                            channel: ChannelId::new(from_uuid(row.channel_id)),
                            filter: row.filter_cel,
                            enabled: row.enabled,
                            digest_interval: row
                                .digest_interval_s
                                .and_then(|s| u64::try_from(s).ok())
                                .map(Duration::from_secs),
                        },
                    })
                })
                .collect())
        })
    }

    fn delete_route<'a>(
        &'a self,
        audit: &'a AuditEntry,
        stored: &'a StoredRoute,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            let removed =
                sqlx::query!("DELETE FROM alert_routes WHERE id = $1", to_uuid(stored.id))
                    .execute(&mut *tx)
                    .await
                    .map_err(repo_db)?
                    .rows_affected();
            if removed == 0 {
                return Err(RepoError::NotFound);
            }
            let (org, team) = scope_owner(&stored.route.scope);
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_route.delete",
                    target_kind: "alert_route",
                    target_id: stored.id.to_string(),
                    org,
                    team,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn create_silence<'a>(
        &'a self,
        audit: &'a AuditEntry,
        stored: &'a StoredSilence,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            sqlx::query!(
                "INSERT INTO alert_silences (id, matcher, starts_at, ends_at, created_by, reason)
                 VALUES ($1, $2,
                         timestamptz 'epoch' + $3::bigint * interval '1 microsecond',
                         timestamptz 'epoch' + $4::bigint * interval '1 microsecond', $5, $6)",
                to_uuid(stored.id),
                matcher_of(&stored.silence),
                ts_to_micros(stored.silence.starts_at),
                ts_to_micros(stored.silence.ends_at),
                stored.created_by,
                stored.reason
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
            let (org, team) = scope_owner(&stored.silence.scope);
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_silence.create",
                    target_kind: "alert_silence",
                    target_id: stored.id.to_string(),
                    org,
                    team,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn stored_silences(
        &self,
        reach: &AdminReach,
    ) -> Boxed<'_, Result<Vec<StoredSilence>, RepoError>> {
        // The matcher keeps the scope's organization as its text id (`matcher_of`).
        let (all, orgs): (bool, Vec<String>) = match reach {
            AdminReach::All => (true, Vec::new()),
            AdminReach::Orgs(orgs) => (false, orgs.iter().map(ToString::to_string).collect()),
        };
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT id, matcher, created_by, reason,
                          (extract(epoch FROM starts_at) * 1000000)::bigint AS "starts!",
                          (extract(epoch FROM ends_at) * 1000000)::bigint AS "ends!"
                     FROM alert_silences
                    WHERE $1 OR matcher->'scope'->>'org_id' = ANY($2)
                    ORDER BY id"#,
                all,
                &orgs
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                let (starts, ends) = (
                    ts_from_micros(row.starts).map_err(repo_db)?,
                    ts_from_micros(row.ends).map_err(repo_db)?,
                );
                match silence_of(&row.matcher, starts, ends) {
                    Some(silence) => out.push(StoredSilence {
                        id: from_uuid(row.id),
                        silence,
                        created_by: row.created_by,
                        reason: row.reason,
                    }),
                    None => tracing::warn!("alert silence is unreadable and is skipped"),
                }
            }
            Ok(out)
        })
    }

    fn delete_silence<'a>(
        &'a self,
        audit: &'a AuditEntry,
        stored: &'a StoredSilence,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            let removed = sqlx::query!(
                "DELETE FROM alert_silences WHERE id = $1",
                to_uuid(stored.id)
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?
            .rows_affected();
            if removed == 0 {
                return Err(RepoError::NotFound);
            }
            let (org, team) = scope_owner(&stored.silence.scope);
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_silence.delete",
                    target_kind: "alert_silence",
                    target_id: stored.id.to_string(),
                    org,
                    team,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }
}

impl AlertAdminExtraRepo for PgAlerts {
    fn update_channel<'a>(
        &'a self,
        audit: &'a AuditEntry,
        row: &'a ChannelRow,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            let changed = sqlx::query!(
                "UPDATE alert_channels SET config = $2, credential_id = $3, status = $4
                  WHERE id = $1",
                to_uuid(row.id.ulid()),
                row.config,
                row.credential.map(|c| to_uuid(c.ulid())),
                if row.active { "active" } else { "disabled" }
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?
            .rows_affected();
            if changed == 0 {
                return Err(RepoError::NotFound);
            }
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "alert_channel.update",
                    target_kind: "alert_channel",
                    target_id: row.id.to_string(),
                    org: row.owner_org,
                    team: None,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn audit_channel_test<'a>(
        &'a self,
        audit: &'a AuditEntry,
        row: &'a ChannelRow,
        result: &'a str,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut conn = self.pool.acquire().await.map_err(repo_db)?;
            write_audit_details(
                &mut conn,
                audit,
                Audited {
                    action: "alert_channel.test",
                    target_kind: "alert_channel",
                    target_id: row.id.to_string(),
                    org: row.owner_org,
                    team: None,
                },
                &serde_json::json!({ "result": result }),
            )
            .await
            .map_err(repo_db)
        })
    }

    fn history(
        &self,
        reach: &AdminReach,
        limit: u32,
    ) -> Boxed<'_, Result<Vec<HistoryRow>, RepoError>> {
        let (all, orgs) = reach_params(reach);
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT d.alert_type, d.dedup_key, d.channel_id, d.template, d.result,
                          (extract(epoch FROM d.attempted_at) * 1000000)::bigint AS "at!",
                          COALESCE(s.count, 0) AS "count!"
                     FROM alert_deliveries d
                     LEFT JOIN alert_channels c ON c.id = d.channel_id
                     LEFT JOIN alert_state s
                       ON s.alert_type = d.alert_type AND s.dedup_key = d.dedup_key
                    WHERE $1 OR c.owner_org = ANY($2)
                    ORDER BY d.attempted_at DESC, d.id
                    LIMIT $3"#,
                all,
                &orgs,
                i64::from(limit)
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                out.push(HistoryRow {
                    alert_type: row.alert_type,
                    dedup_key: row.dedup_key,
                    channel: ChannelId::new(from_uuid(row.channel_id)),
                    template: row.template,
                    result: row.result,
                    attempted_at: ts_from_micros(row.at).map_err(repo_db)?,
                    count: row.count,
                });
            }
            Ok(out)
        })
    }

    fn detector_settings(
        &self,
        reach: &AdminReach,
    ) -> Boxed<'_, Result<Vec<DetectorSetting>, RepoError>> {
        let (all, orgs) = reach_params(reach);
        Box::pin(async move {
            let rows = sqlx::query!(
                "SELECT detector, org_id, settings FROM alert_detector_settings
                  WHERE $1 OR org_id = ANY($2)
                  ORDER BY detector, org_id NULLS FIRST",
                all,
                &orgs
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .map(|row| DetectorSetting {
                    detector: row.detector,
                    org: row.org_id.map(|org| OrgId::new(from_uuid(org))),
                    settings: row.settings,
                })
                .collect())
        })
    }

    fn set_detector_setting<'a>(
        &'a self,
        audit: &'a AuditEntry,
        setting: &'a DetectorSetting,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            sqlx::query!(
                "INSERT INTO alert_detector_settings (detector, org_id, settings)
                 VALUES ($1, $2, $3)
                 ON CONFLICT (detector, org_id) DO UPDATE
                   SET settings = EXCLUDED.settings, updated_at = now()",
                setting.detector,
                setting.org.map(|org| to_uuid(org.ulid())),
                setting.settings
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
            write_audit_details(
                &mut tx,
                audit,
                Audited {
                    action: "alert_detector.update",
                    target_kind: "alert_detector",
                    target_id: setting.detector.clone(),
                    org: setting.org,
                    team: None,
                },
                &serde_json::json!({ "settings": setting.settings }),
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn email_events(&self, org: Option<OrgId>) -> Boxed<'_, Result<Vec<EmailEventRow>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                "SELECT event, enabled, template FROM email_event_settings
                  WHERE org_id IS NOT DISTINCT FROM $1 ORDER BY event",
                org.map(|org| to_uuid(org.ulid()))
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .map(|row| EmailEventRow {
                    event: row.event,
                    enabled: row.enabled,
                    template: row.template,
                })
                .collect())
        })
    }

    fn set_email_event<'a>(
        &'a self,
        audit: &'a AuditEntry,
        org: Option<OrgId>,
        row: &'a EmailEventRow,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            sqlx::query!(
                "INSERT INTO email_event_settings (org_id, event, enabled, template)
                 VALUES ($1, $2, $3, $4)
                 ON CONFLICT (org_id, event) DO UPDATE
                   SET enabled = EXCLUDED.enabled, template = EXCLUDED.template",
                org.map(|org| to_uuid(org.ulid())),
                row.event,
                row.enabled,
                row.template
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "email_event_setting.update",
                    target_kind: "email_event_setting",
                    target_id: row.event.clone(),
                    org,
                    team: None,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }

    fn reset_email_events<'a>(
        &'a self,
        audit: &'a AuditEntry,
        org: Option<OrgId>,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(async move {
            let mut tx = self.pool.begin().await.map_err(repo_db)?;
            sqlx::query!(
                "DELETE FROM email_event_settings WHERE org_id IS NOT DISTINCT FROM $1",
                org.map(|org| to_uuid(org.ulid()))
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?;
            write_audit(
                &mut tx,
                audit,
                Audited {
                    action: "email_event_setting.reset",
                    target_kind: "email_event_setting",
                    target_id: org.map_or_else(|| "platform".to_owned(), |o| o.to_string()),
                    org,
                    team: None,
                },
            )
            .await
            .map_err(repo_db)?;
            tx.commit().await.map_err(repo_db)
        })
    }
}

impl ProblemCursors for PgAlerts {
    fn problem_cursors(&self) -> Boxed<'_, Result<Vec<ProblemCursor>, RepoError>> {
        Box::pin(async move {
            let rows = sqlx::query!(
                r#"SELECT i.id AS "id!", i.org_id, i.kind AS "kind!", c.state AS "state!"
                     FROM integrations i
                     JOIN integration_cursors c ON c.integration_id = i.id
                    WHERE c.state IN ('misconfigured', 'stalled') AND i.kind <> 'internal'
                    ORDER BY i.id"#
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .filter_map(|row| {
                    let state = match row.state.as_str() {
                        "misconfigured" => ProblemState::Misconfigured,
                        "stalled" => ProblemState::Stalled,
                        _ => return None,
                    };
                    Some(ProblemCursor {
                        integration: IntegrationId::new(from_uuid(row.id)),
                        org: row.org_id.map(|org| OrgId::new(from_uuid(org))),
                        kind: row.kind,
                        state,
                    })
                })
                .collect())
        })
    }
}

impl FailedJobs for PgAlerts {
    fn failed_jobs(&self, at_least: u32) -> Boxed<'_, Result<Vec<FailedJob>, RepoError>> {
        Box::pin(async move {
            let floor = i32::try_from(at_least).unwrap_or(i32::MAX);
            let rows = sqlx::query!(
                r#"SELECT job_name AS "job_name!", consecutive_failures AS "failures!"
                     FROM job_runs
                    WHERE consecutive_failures >= $1
                    ORDER BY job_name"#,
                floor
            )
            .fetch_all(&self.pool)
            .await
            .map_err(repo_db)?;
            Ok(rows
                .into_iter()
                .map(|row| FailedJob {
                    name: row.job_name,
                    failures: u32::try_from(row.failures).unwrap_or(0),
                })
                .collect())
        })
    }
}
