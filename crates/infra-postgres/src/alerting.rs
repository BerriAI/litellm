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
    ChannelId, CredentialId, DeploymentId, OperationId, OrgId, RequestId, TeamId,
};
use litellm_ports::alerting::{
    AlertDelivery, AlertRepo, AlertStateRow, ChannelKind, ChannelRow, ConsumerLag, CoreChannelRepo,
    EmailEventSettings, EmailEventSettingsStore, HangingOperation, HangingRepo, RecipientRepo,
};
use litellm_ports::integration::RepoError;
use serde_json::Value;
use sqlx::PgPool;

use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::integrations::{Boxed, repo_db};
use crate::pools::PgPools;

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
