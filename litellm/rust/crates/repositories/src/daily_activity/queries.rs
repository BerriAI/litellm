use super::{
    ActivityExport, ActivityExportPage, ActivityPages, ActivityRollup, ActivityScope,
    ActivitySource,
};
use crate::RawJson;
use flate2::{Compression, write::ZlibEncoder};
use futures_util::{TryStreamExt, stream::BoxStream};
use litellm_db::Error;
use std::io::Write;

struct Rollup {
    day: Option<String>,
    api_key: Option<String>,
    entity_id: Option<String>,
    payload: RawJson,
}

type Rollups<'e> = BoxStream<'e, Result<Rollup, sqlx::Error>>;

fn rollups<'e, 'c: 'e>(
    executor: impl sqlx::PgExecutor<'c> + 'e,
    scope: ActivityScope<'e>,
    kind: ActivityRollup,
    limit: i64,
    page_dates: Option<(&'e str, &'e str)>,
) -> Rollups<'e> {
    let (first, last) = page_dates.unzip();
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_as!(Rollup, $path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).fetch(litellm_db::Statements::new(executor,false))
        };
    }
    match kind {
        ActivityRollup::Grouped => match scope.source {
            ActivitySource::User => read!(
                "src/daily_activity/queries/grouped_user.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Team => read!(
                "src/daily_activity/queries/grouped_team.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Tag => read!(
                "src/daily_activity/queries/grouped_tag.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Organization => read!(
                "src/daily_activity/queries/grouped_organization.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Customer => read!(
                "src/daily_activity/queries/grouped_customer.sql",
                limit,
                first,
                last
            ),
            ActivitySource::CustomerByTeam => read!(
                "src/daily_activity/queries/grouped_customer_by_team.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Member => read!(
                "src/daily_activity/queries/grouped_member.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Agent => read!(
                "src/daily_activity/queries/grouped_agent.sql",
                limit,
                first,
                last
            ),
        },
        ActivityRollup::Entities => match scope.source {
            ActivitySource::User => read!(
                "src/daily_activity/queries/entities_user.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Team => read!(
                "src/daily_activity/queries/entities_team.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Tag => read!(
                "src/daily_activity/queries/entities_tag.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Organization => read!(
                "src/daily_activity/queries/entities_organization.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Customer => read!(
                "src/daily_activity/queries/entities_customer.sql",
                limit,
                first,
                last
            ),
            ActivitySource::CustomerByTeam => read!(
                "src/daily_activity/queries/entities_customer_by_team.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Member => read!(
                "src/daily_activity/queries/entities_member.sql",
                limit,
                first,
                last
            ),
            ActivitySource::Agent => read!(
                "src/daily_activity/queries/entities_agent.sql",
                limit,
                first,
                last
            ),
        },
        ActivityRollup::Guardrails => match scope.source {
            ActivitySource::User => read!("src/daily_activity/queries/guardrails_user.sql"),
            ActivitySource::Team => read!("src/daily_activity/queries/guardrails_team.sql"),
            ActivitySource::Tag => read!("src/daily_activity/queries/guardrails_tag.sql"),
            ActivitySource::Organization => {
                read!("src/daily_activity/queries/guardrails_organization.sql")
            }
            ActivitySource::Customer => read!("src/daily_activity/queries/guardrails_customer.sql"),
            ActivitySource::CustomerByTeam => {
                read!("src/daily_activity/queries/guardrails_customer_by_team.sql")
            }
            ActivitySource::Member => read!("src/daily_activity/queries/guardrails_member.sql"),
            ActivitySource::Agent => read!("src/daily_activity/queries/guardrails_agent.sql"),
        },
    }
}

pub(super) async fn report_rows(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    kind: ActivityRollup,
    limit: i64,
    page_dates: Option<(&str, &str)>,
) -> Result<Vec<RawJson>, Error> {
    Ok(rollups(executor, scope, kind, limit, page_dates)
        .map_ok(|row| row.payload)
        .try_collect()
        .await?)
}

fn compress(rows: &[RawJson]) -> Result<Vec<u8>, Error> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(b"[").map_err(sqlx::Error::Io)?;
    for (index, row) in rows.iter().enumerate() {
        if index > 0 {
            encoder.write_all(b",").map_err(sqlx::Error::Io)?;
        }
        encoder
            .write_all(row.get().as_bytes())
            .map_err(sqlx::Error::Io)?;
    }
    encoder.write_all(b"]").map_err(sqlx::Error::Io)?;
    Ok(encoder.finish().map_err(sqlx::Error::Io)?)
}

pub(super) async fn report_pages(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    kind: ActivityRollup,
    limit: i64,
) -> Result<ActivityPages, Error> {
    const ROWS_PER_PAGE: usize = 256;
    let mut stream = rollups(executor, scope, kind, limit, None);
    let mut result = ActivityPages::default();
    let mut page = Vec::with_capacity(ROWS_PER_PAGE);
    let mut day = None;
    while let Some(row) = stream.try_next().await? {
        if !page.is_empty() && (day != row.day || page.len() == ROWS_PER_PAGE) {
            result.pages.push((day, compress(&page)?));
            page.clear();
        }
        day = row.day;
        if let Some(key) = row.api_key.filter(|value| !value.is_empty()) {
            result.api_keys.insert(key);
        }
        if let Some(entity) = row.entity_id.filter(|value| !value.is_empty()) {
            result.entity_ids.insert(entity);
        }
        page.push(row.payload);
    }
    if !page.is_empty() {
        result.pages.push((day, compress(&page)?));
    }
    Ok(result)
}

pub(super) async fn daily_count(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
) -> Result<i64, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_one(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!("src/daily_activity/queries/daily_count_user.sql"),
        ActivitySource::Team => read!("src/daily_activity/queries/daily_count_team.sql"),
        ActivitySource::Tag => read!("src/daily_activity/queries/daily_count_tag.sql"),
        ActivitySource::Organization => {
            read!("src/daily_activity/queries/daily_count_organization.sql")
        }
        ActivitySource::Customer => read!("src/daily_activity/queries/daily_count_customer.sql"),
        ActivitySource::CustomerByTeam => {
            read!("src/daily_activity/queries/daily_count_customer_by_team.sql")
        }
        ActivitySource::Member => read!("src/daily_activity/queries/daily_count_member.sql"),
        ActivitySource::Agent => read!("src/daily_activity/queries/daily_count_agent.sql"),
    })
}

pub(super) async fn daily_page(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    limit: i64,
    offset: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!(
            "src/daily_activity/queries/daily_page_user.sql",
            limit,
            offset
        ),
        ActivitySource::Team => read!(
            "src/daily_activity/queries/daily_page_team.sql",
            limit,
            offset
        ),
        ActivitySource::Tag => read!(
            "src/daily_activity/queries/daily_page_tag.sql",
            limit,
            offset
        ),
        ActivitySource::Organization => read!(
            "src/daily_activity/queries/daily_page_organization.sql",
            limit,
            offset
        ),
        ActivitySource::Customer => read!(
            "src/daily_activity/queries/daily_page_customer.sql",
            limit,
            offset
        ),
        ActivitySource::CustomerByTeam => read!(
            "src/daily_activity/queries/daily_page_customer_by_team.sql",
            limit,
            offset
        ),
        ActivitySource::Member => read!(
            "src/daily_activity/queries/daily_page_member.sql",
            limit,
            offset
        ),
        ActivitySource::Agent => read!(
            "src/daily_activity/queries/daily_page_agent.sql",
            limit,
            offset
        ),
    })
}

pub(super) async fn key_page(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    limit: i64,
    offset: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!(
            "src/daily_activity/queries/key_page_user.sql",
            limit,
            offset
        ),
        ActivitySource::Team => read!(
            "src/daily_activity/queries/key_page_team.sql",
            limit,
            offset
        ),
        ActivitySource::Tag => read!("src/daily_activity/queries/key_page_tag.sql", limit, offset),
        ActivitySource::Organization => read!(
            "src/daily_activity/queries/key_page_organization.sql",
            limit,
            offset
        ),
        ActivitySource::Customer => read!(
            "src/daily_activity/queries/key_page_customer.sql",
            limit,
            offset
        ),
        ActivitySource::CustomerByTeam => read!(
            "src/daily_activity/queries/key_page_customer_by_team.sql",
            limit,
            offset
        ),
        ActivitySource::Member => read!(
            "src/daily_activity/queries/key_page_member.sql",
            limit,
            offset
        ),
        ActivitySource::Agent => read!(
            "src/daily_activity/queries/key_page_agent.sql",
            limit,
            offset
        ),
    })
}

pub(super) async fn user_page(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    limit: i64,
    offset: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!(
            "src/daily_activity/queries/user_page_user.sql",
            limit,
            offset
        ),
        ActivitySource::Team => read!(
            "src/daily_activity/queries/user_page_team.sql",
            limit,
            offset
        ),
        ActivitySource::Tag => read!(
            "src/daily_activity/queries/user_page_tag.sql",
            limit,
            offset
        ),
        ActivitySource::Organization => read!(
            "src/daily_activity/queries/user_page_organization.sql",
            limit,
            offset
        ),
        ActivitySource::Customer => read!(
            "src/daily_activity/queries/user_page_customer.sql",
            limit,
            offset
        ),
        ActivitySource::CustomerByTeam => read!(
            "src/daily_activity/queries/user_page_customer_by_team.sql",
            limit,
            offset
        ),
        ActivitySource::Member => read!(
            "src/daily_activity/queries/user_page_member.sql",
            limit,
            offset
        ),
        ActivitySource::Agent => read!(
            "src/daily_activity/queries/user_page_agent.sql",
            limit,
            offset
        ),
    })
}

pub(super) async fn search_keys(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    search: &str,
    limit: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!(
            "src/daily_activity/queries/search_keys_user.sql",
            search,
            limit
        ),
        ActivitySource::Team => read!(
            "src/daily_activity/queries/search_keys_team.sql",
            search,
            limit
        ),
        ActivitySource::Tag => read!(
            "src/daily_activity/queries/search_keys_tag.sql",
            search,
            limit
        ),
        ActivitySource::Organization => read!(
            "src/daily_activity/queries/search_keys_organization.sql",
            search,
            limit
        ),
        ActivitySource::Customer => read!(
            "src/daily_activity/queries/search_keys_customer.sql",
            search,
            limit
        ),
        ActivitySource::CustomerByTeam => read!(
            "src/daily_activity/queries/search_keys_customer_by_team.sql",
            search,
            limit
        ),
        ActivitySource::Member => read!(
            "src/daily_activity/queries/search_keys_member.sql",
            search,
            limit
        ),
        ActivitySource::Agent => read!(
            "src/daily_activity/queries/search_keys_agent.sql",
            search,
            limit
        ),
    })
}

pub(super) async fn top_keys_for_model(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    by_group: bool,
    model: &str,
    limit: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!(
            "src/daily_activity/queries/top_keys_for_model_user.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::Team => read!(
            "src/daily_activity/queries/top_keys_for_model_team.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::Tag => read!(
            "src/daily_activity/queries/top_keys_for_model_tag.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::Organization => read!(
            "src/daily_activity/queries/top_keys_for_model_organization.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::Customer => read!(
            "src/daily_activity/queries/top_keys_for_model_customer.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::CustomerByTeam => read!(
            "src/daily_activity/queries/top_keys_for_model_customer_by_team.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::Member => read!(
            "src/daily_activity/queries/top_keys_for_model_member.sql",
            by_group,
            model,
            limit
        ),
        ActivitySource::Agent => read!(
            "src/daily_activity/queries/top_keys_for_model_agent.sql",
            by_group,
            model,
            limit
        ),
    })
}

pub(super) async fn cache_leakage(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    limit: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(match scope.source {
        ActivitySource::User => read!("src/daily_activity/queries/cache_leakage_user.sql", limit),
        ActivitySource::Team => read!("src/daily_activity/queries/cache_leakage_team.sql", limit),
        ActivitySource::Tag => read!("src/daily_activity/queries/cache_leakage_tag.sql", limit),
        ActivitySource::Organization => read!(
            "src/daily_activity/queries/cache_leakage_organization.sql",
            limit
        ),
        ActivitySource::Customer => read!(
            "src/daily_activity/queries/cache_leakage_customer.sql",
            limit
        ),
        ActivitySource::CustomerByTeam => read!(
            "src/daily_activity/queries/cache_leakage_customer_by_team.sql",
            limit
        ),
        ActivitySource::Member => {
            read!("src/daily_activity/queries/cache_leakage_member.sql", limit)
        }
        ActivitySource::Agent => read!("src/daily_activity/queries/cache_leakage_agent.sql", limit),
    })
}

pub(super) async fn customer_teams(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    row_ids: Option<&[String]>,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(read!(
        "src/daily_activity/queries/customer_teams_customer_by_team.sql",
        row_ids
    ))
}

pub(super) async fn customer_rows(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    offset: i64,
    limit: i64,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    Ok(if scope.source == ActivitySource::CustomerByTeam {
        read!(
            "src/daily_activity/queries/customer_rows_customer_by_team.sql",
            offset,
            limit
        )
    } else {
        read!(
            "src/daily_activity/queries/customer_rows_customer.sql",
            offset,
            limit
        )
    })
}

pub(super) async fn export_daily(
    executor: impl sqlx::PgExecutor<'_>,
    scope: ActivityScope<'_>,
    page: ActivityExportPage<'_>,
) -> Result<Vec<RawJson>, Error> {
    macro_rules! read {
        ($path:literal $(, $value:expr)*) => {
            sqlx::query_file_scalar!($path,
                scope.start, scope.end, scope.ids, scope.excluded, scope.keys, sqlx::types::Json(scope.filters) as _
                $(, $value)*
            ).persistent(false).fetch_all(executor).await?
        };
    }
    let (date, entity, key) = match page.after {
        Some((day, entity, key)) => (Some(day), Some(entity), Some(key)),
        None => (None, None, None),
    };
    let kind = page.kind.as_ref();
    Ok(match (page.kind, page.redact) {
        (ActivityExport::Daily | ActivityExport::DailyWithModels, _) => match scope.source {
            ActivitySource::User => read!(
                "src/daily_activity/queries/export_totals_user.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Team => read!(
                "src/daily_activity/queries/export_totals_team.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Tag => read!(
                "src/daily_activity/queries/export_totals_tag.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Organization => read!(
                "src/daily_activity/queries/export_totals_organization.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Customer => read!(
                "src/daily_activity/queries/export_totals_customer.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::CustomerByTeam => read!(
                "src/daily_activity/queries/export_totals_customer_by_team.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Member => read!(
                "src/daily_activity/queries/export_totals_member.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Agent => read!(
                "src/daily_activity/queries/export_totals_agent.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
        },
        (_, None) => match scope.source {
            ActivitySource::User => read!(
                "src/daily_activity/queries/export_accounts_user.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Team => read!(
                "src/daily_activity/queries/export_accounts_team.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Tag => read!(
                "src/daily_activity/queries/export_accounts_tag.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Organization => read!(
                "src/daily_activity/queries/export_accounts_organization.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Customer => read!(
                "src/daily_activity/queries/export_accounts_customer.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::CustomerByTeam => read!(
                "src/daily_activity/queries/export_accounts_customer_by_team.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Member => read!(
                "src/daily_activity/queries/export_accounts_member.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
            ActivitySource::Agent => read!(
                "src/daily_activity/queries/export_accounts_agent.sql",
                kind,
                date,
                entity,
                key,
                page.limit
            ),
        },
        (_, Some(redact)) => match scope.source {
            ActivitySource::User => read!(
                "src/daily_activity/queries/export_details_user.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::Team => read!(
                "src/daily_activity/queries/export_details_team.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::Tag => read!(
                "src/daily_activity/queries/export_details_tag.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::Organization => read!(
                "src/daily_activity/queries/export_details_organization.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::Customer => read!(
                "src/daily_activity/queries/export_details_customer.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::CustomerByTeam => read!(
                "src/daily_activity/queries/export_details_customer_by_team.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::Member => read!(
                "src/daily_activity/queries/export_details_member.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
            ActivitySource::Agent => read!(
                "src/daily_activity/queries/export_details_agent.sql",
                kind,
                date,
                entity,
                key,
                page.limit,
                redact
            ),
        },
    })
}
