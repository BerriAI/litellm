use super::{
    DiscoveryCompletion, DiscoveryEdit, DiscoveryPage, DiscoveryState, NewDiscoverySource,
    ObservedAgent,
};
use chrono::{DateTime, Utc};
use litellm_db::Error;
use serde_json::value::RawValue;
use uuid::Uuid;

use crate::{RawJson, database::Transaction};

pub(super) async fn load(
    tx: &mut Transaction<'_>,
    key: &str,
    read: bool,
    setup: bool,
) -> Result<DiscoveryState, Error> {
    let marker = format!("{key}:initialized");
    if setup {
        sqlx::query_file!("src/discovery/queries/initialize.sql", &marker, key)
            .execute(tx.executor())
            .await?;
    }
    let setting = if read {
        sqlx::query_file_scalar!("src/discovery/queries/read_switch.sql", key)
            .fetch_optional(tx.executor())
            .await?
    } else {
        sqlx::query_file_scalar!("src/discovery/queries/lock_switch.sql", key)
            .fetch_optional(tx.executor())
            .await?
    };
    sqlx::query_file!("src/discovery/queries/verify_inventory.sql")
        .fetch_optional(tx.executor())
        .await?;
    let sources = if read {
        sqlx::query_file_scalar!("src/discovery/queries/read_sources.sql")
            .fetch_all(tx.executor())
            .await?
    } else {
        sqlx::query_file_scalar!("src/discovery/queries/lock_sources.sql")
            .fetch_all(tx.executor())
            .await?
    };
    let initialized = setting.is_some()
        || !sources.is_empty()
        || sqlx::query_file_scalar!("src/discovery/queries/initialized.sql", marker)
            .fetch_one(tx.executor())
            .await?;
    let now = sqlx::query_file_scalar!("src/discovery/queries/clock.sql")
        .fetch_one(tx.executor())
        .await?;
    Ok(DiscoveryState {
        setting,
        initialized,
        sources,
        now,
    })
}

pub(super) async fn inventory(
    tx: &mut Transaction<'_>,
    ids: &[Uuid],
    missing: bool,
    after_source: Option<Uuid>,
    after_agent: Option<&str>,
) -> Result<DiscoveryPage, Error> {
    let agents = sqlx::query_file_scalar!(
        "src/discovery/queries/inventory.sql",
        ids,
        missing,
        after_source,
        after_agent
    )
    .fetch_all(tx.executor())
    .await?;
    let counts = sqlx::query_file!("src/discovery/queries/counts.sql", ids, missing)
        .fetch_all(tx.executor())
        .await?
        .into_iter()
        .map(|r| (r.source_id, r.total))
        .collect();
    Ok(DiscoveryPage { agents, counts })
}

fn copy_field(bytes: &mut Vec<u8>, text: &str) {
    for b in text.bytes() {
        match b {
            b'\\' => bytes.extend_from_slice(b"\\\\"),
            b'\n' => bytes.extend_from_slice(b"\\n"),
            b'\r' => bytes.extend_from_slice(b"\\r"),
            b'\t' => bytes.extend_from_slice(b"\\t"),
            _ => bytes.push(b),
        }
    }
}

pub(super) async fn observe(
    tx: &mut Transaction<'_>,
    agents: &[ObservedAgent],
) -> Result<(), Error> {
    sqlx::query_file!("src/discovery/queries/stage.sql")
        .execute(tx.executor())
        .await?;
    let mut writer = tx
        .copy_in(sqlx::query_file!("src/discovery/queries/copy_observed.sql"))
        .await?;
    let mut bytes = Vec::with_capacity(65536);
    for agent in agents {
        copy_field(&mut bytes, &agent.external_id);
        bytes.push(b'\t');
        copy_field(&mut bytes, &agent.name);
        bytes.push(b'\t');
        match &agent.version {
            Some(version) => copy_field(&mut bytes, version),
            None => bytes.extend_from_slice(b"\\N"),
        }
        bytes.push(b'\n');
        if bytes.len() >= 65536 {
            writer.send(&bytes[..]).await?;
            bytes.clear();
        }
    }
    if !bytes.is_empty() {
        writer.send(&bytes[..]).await?;
    }
    writer.finish().await?;
    Ok(())
}

pub(super) async fn publish(
    tx: &mut Transaction<'_>,
    now: DateTime<Utc>,
    source_id: Uuid,
) -> Result<(), Error> {
    let missing = sqlx::query_file!("src/discovery/queries/mark_missing.sql", now, source_id)
        .execute(tx.executor())
        .await?
        .rows_affected();
    let changed = sqlx::query_file!("src/discovery/queries/upsert_observed.sql", now, source_id)
        .execute(tx.executor())
        .await?
        .rows_affected();
    sqlx::query_file!("src/discovery/queries/refresh_seen.sql", now, source_id)
        .execute(tx.executor())
        .await?;
    if changed != 0 || missing != 0 {
        sqlx::query_file!("src/discovery/queries/bump_inventory.sql", source_id)
            .execute(tx.executor())
            .await?;
    }
    Ok(())
}

pub(super) async fn held(executor: impl sqlx::PgExecutor<'_>) -> Result<Option<RawJson>, Error> {
    Ok(sqlx::query_file_scalar!("src/discovery/queries/held.sql")
        .fetch_optional(executor)
        .await?)
}

pub(super) async fn end_scan(
    executor: impl sqlx::PgExecutor<'_>,
    completion: &DiscoveryCompletion,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/discovery/queries/end_scan.sql",
        completion.outcome,
        completion.failure,
        completion.due,
        completion.failures,
        completion.crashes,
        completion.retry_after,
        completion.pause,
        completion.succeeded,
        completion.source_id
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn claim(
    executor: impl sqlx::PgExecutor<'_>,
    scan_id: Uuid,
    expires: DateTime<Utc>,
    attempted: DateTime<Utc>,
    source_id: Uuid,
) -> Result<Option<RawJson>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/discovery/queries/claim.sql",
        scan_id,
        expires,
        attempted,
        source_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn renew(
    executor: impl sqlx::PgExecutor<'_>,
    seconds: f64,
    source_id: Uuid,
) -> Result<bool, Error> {
    Ok(
        sqlx::query_file!("src/discovery/queries/renew.sql", seconds, source_id)
            .execute(executor)
            .await?
            .rows_affected()
            == 1,
    )
}

pub(super) async fn live(
    executor: impl sqlx::PgExecutor<'_>,
    source_id: Uuid,
) -> Result<bool, Error> {
    Ok(
        sqlx::query_file_scalar!("src/discovery/queries/live.sql", source_id)
            .fetch_one(executor)
            .await?,
    )
}

pub(super) async fn back_off(
    executor: impl sqlx::PgExecutor<'_>,
    until: DateTime<Utc>,
    source_id: Uuid,
) -> Result<(), Error> {
    sqlx::query_file!("src/discovery/queries/back_off.sql", until, source_id)
        .execute(executor)
        .await?;
    Ok(())
}

pub(super) async fn purge(
    executor: impl sqlx::PgExecutor<'_>,
    cutoff: DateTime<Utc>,
) -> Result<bool, Error> {
    Ok(sqlx::query_file!("src/discovery/queries/purge.sql", cutoff)
        .execute(executor)
        .await?
        .rows_affected()
        != 0)
}

pub(super) async fn create(
    executor: impl sqlx::PgExecutor<'_>,
    source: &NewDiscoverySource,
) -> Result<Option<RawJson>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/discovery/queries/create.sql",
        source.source_id,
        source.name,
        source.credential_name,
        source.scope,
        source.provider,
        source.account,
        source.project,
        source.region,
        source.project_number,
        source.interval_seconds,
        source.due
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn edit(
    executor: impl sqlx::PgExecutor<'_>,
    edit: &DiscoveryEdit,
) -> Result<Option<RawJson>, Error> {
    Ok(sqlx::query_file_scalar!(
        "src/discovery/queries/edit.sql",
        edit.name,
        edit.interval_seconds,
        edit.credential_name,
        edit.state,
        edit.moved,
        edit.due,
        edit.source_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn set_switch(
    executor: impl sqlx::PgExecutor<'_>,
    setting: &RawValue,
    key: &str,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/discovery/queries/set_switch.sql",
        sqlx::types::Json(setting) as _,
        key
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn schedule(
    executor: impl sqlx::PgExecutor<'_>,
    due: DateTime<Utc>,
    source_id: Uuid,
) -> Result<(), Error> {
    sqlx::query_file!("src/discovery/queries/schedule.sql", due, source_id)
        .execute(executor)
        .await?;
    Ok(())
}

pub(super) async fn schedule_all(
    executor: impl sqlx::PgExecutor<'_>,
    now: DateTime<Utc>,
) -> Result<(), Error> {
    sqlx::query_file!("src/discovery/queries/schedule_all.sql", now)
        .execute(executor)
        .await?;
    Ok(())
}

pub(super) async fn registrations(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<RawJson>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/discovery/queries/registrations.sql")
            .fetch_all(executor)
            .await?,
    )
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use litellm_db::Checkout;
    use rstest::rstest;
    use sqlx::{Executor, PgPool};

    use super::*;
    use crate::{
        database::{DefaultSchema, Session},
        test_support::database_pool,
    };

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn streamed_agents_preserve_copy_delimiters_and_nullable_versions(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let connection = database_pool?.acquire().await?;
        let mut session = Session::new(Checkout::unpooled(connection), false);
        let source_id = Uuid::new_v4();
        let agents = [
            ObservedAgent {
                external_id: "a\t\\.\n".into(),
                name: "One\r\nTwo\t東京".into(),
                version: None,
            },
            ObservedAgent {
                external_id: "b".into(),
                name: "\\N".into(),
                version: Some(String::new()),
            },
            ObservedAgent {
                external_id: "c".into(),
                name: "Billing".into(),
                version: Some("\\N".into()),
            },
        ];
        let (page, state) = session.transaction(DefaultSchema::SearchPath, async |tx| {
            tx.executor().execute(concat!(
                "CREATE TEMP TABLE \"LiteLLM_Config\" (LIKE public.\"LiteLLM_Config\" INCLUDING ALL) ON COMMIT DROP;",
                "CREATE TEMP TABLE \"LiteLLM_ResourceDiscoverySource\" (LIKE public.\"LiteLLM_ResourceDiscoverySource\" INCLUDING ALL) ON COMMIT DROP;",
                "CREATE TEMP TABLE \"LiteLLM_ResourceDiscoveryInventory\" (LIKE public.\"LiteLLM_ResourceDiscoveryInventory\" INCLUDING ALL) ON COMMIT DROP;"
            )).await?;
            let before = load(tx, "resource_discovery", false, true).await?;
            create(tx.executor(), &NewDiscoverySource {
                source_id,
                name: "support".into(),
                provider: "aws_agentcore".into(),
                account: Some("123456789012".into()),
                project: None,
                project_number: None,
                region: Some("us-east-1".into()),
                credential_name: "default".into(),
                scope: "support".into(),
                interval_seconds: 60,
                due: before.now,
            }).await?;
            observe(tx, &agents).await?;
            publish(tx, before.now, source_id).await?;
            let page = inventory(tx, &[source_id], false, None, None).await?;
            let state = load(tx, "resource_discovery", true, false).await?;
            Ok((page, state))
        }).await?;
        assert_eq!(page.counts, [(source_id, agents.len() as i64)]);
        assert_eq!(page.agents.len(), agents.len());
        for (raw, expected) in page.agents.iter().zip(&agents) {
            let record: serde_json::Value = serde_json::from_str(raw.get())?;
            assert_eq!(record["external_id"], expected.external_id);
            assert_eq!(record["name"], expected.name);
            assert_eq!(record["version"], serde_json::json!(expected.version));
        }
        assert_eq!(state.sources.len(), 1);
        let stored: serde_json::Value = serde_json::from_str(state.sources[0].get())?;
        assert_eq!(stored["inventory_revision"], 1);
        Ok(())
    }
}
