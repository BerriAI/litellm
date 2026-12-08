//! `LiteLLM_BudgetScope` reads and writes, and the spend a scope's counter is rebuilt from in
//! `LiteLLM_DailyTeamSpend`.

use litellm_budget_scopes::{GroupBy, ScopeMatch, ScopePolicy};
use serde::Serialize;
use sqlx::{PgExecutor, types::Json};

use litellm_db::Error;

use super::repository::{NewScope, ScopeLimit};

#[macro_rules_attribute::apply(crate::db_row)]
struct ScopeRow {
    scope_id: String,
    budget_id: String,
    matches: Json<ScopeMatch>,
    group_by: Vec<String>,
    max_budget: f64,
    budget_duration: String,
}

impl From<ScopeRow> for ScopePolicy {
    fn from(row: ScopeRow) -> Self {
        Self {
            scope_id: row.scope_id,
            budget_id: row.budget_id,
            matches: row.matches.0,
            group_by: row
                .group_by
                .iter()
                .filter(|dimension| *dimension == "user_id")
                .map(|_| GroupBy::UserId)
                .collect(),
            max_budget: row.max_budget,
            budget_duration: row.budget_duration,
        }
    }
}

fn policies(rows: Vec<ScopeRow>) -> Vec<ScopePolicy> {
    rows.into_iter().map(ScopePolicy::from).collect()
}

pub(super) async fn find_scope(
    executor: impl PgExecutor<'_>,
    scope_id: &str,
) -> Result<Option<ScopePolicy>, Error> {
    Ok(sqlx::query_file_as!(
        ScopeRow,
        "src/budget_scope/queries/find_scope.sql",
        scope_id
    )
    .fetch_optional(executor)
    .await?
    .map(ScopePolicy::from))
}

pub(super) async fn scopes_of_budget(
    executor: impl PgExecutor<'_>,
    budget_id: &str,
) -> Result<Vec<ScopePolicy>, Error> {
    Ok(policies(
        sqlx::query_file_as!(
            ScopeRow,
            "src/budget_scope/queries/scopes_of_budget.sql",
            budget_id
        )
        .fetch_all(executor)
        .await?,
    ))
}

/// The scopes anchored on `team_id`, and those anchored on `org_id` that name the team.
pub(super) async fn scopes_of_team(
    executor: impl PgExecutor<'_>,
    team_id: &str,
    org_id: Option<&str>,
) -> Result<Vec<ScopePolicy>, Error> {
    Ok(policies(
        sqlx::query_file_as!(
            ScopeRow,
            "src/budget_scope/queries/scopes_of_team.sql",
            team_id,
            org_id
        )
        .fetch_all(executor)
        .await?,
    ))
}

pub(super) async fn scopes_of_user(
    executor: impl PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<ScopePolicy>, Error> {
    Ok(policies(
        sqlx::query_file_as!(
            ScopeRow,
            "src/budget_scope/queries/scopes_of_user.sql",
            user_id
        )
        .fetch_all(executor)
        .await?,
    ))
}

pub(super) async fn list_scopes(
    executor: impl PgExecutor<'_>,
    team_id: Option<&str>,
    org_id: Option<&str>,
) -> Result<Vec<ScopePolicy>, Error> {
    Ok(policies(
        sqlx::query_file_as!(
            ScopeRow,
            "src/budget_scope/queries/list_scopes.sql",
            team_id,
            org_id
        )
        .fetch_all(executor)
        .await?,
    ))
}

fn anchor(matches: &ScopeMatch) -> (&'static str, &str) {
    matches
        .anchor()
        .map_or(("team", ""), |anchor| (anchor.kind(), anchor.id()))
}

fn group_by(scope: &NewScope) -> Vec<String> {
    scope
        .group_by
        .iter()
        .map(|GroupBy::UserId| "user_id".to_owned())
        .collect()
}

pub(super) async fn insert_scope_budget(
    executor: impl PgExecutor<'_>,
    budget_id: &str,
    limit: &ScopeLimit,
    actor: &str,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/budget_scope/queries/insert_scope_budget.sql",
        budget_id,
        limit.max_budget,
        limit.budget_duration,
        actor
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn update_scope_budget(
    executor: impl PgExecutor<'_>,
    budget_id: &str,
    limit: &ScopeLimit,
    actor: &str,
) -> Result<(), Error> {
    sqlx::query_file!(
        "src/budget_scope/queries/update_scope_budget.sql",
        budget_id,
        limit.max_budget,
        limit.budget_duration,
        actor
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn insert_scope(
    executor: impl PgExecutor<'_>,
    scope: &NewScope,
    actor: &str,
) -> Result<(), Error> {
    let (anchor_type, anchor_id) = anchor(&scope.matches);
    sqlx::query_file!(
        "src/budget_scope/queries/insert_scope.sql",
        scope.scope_id,
        scope.budget_id,
        anchor_type,
        anchor_id,
        Json(&scope.matches) as _,
        &group_by(scope),
        actor
    )
    .execute(executor)
    .await?;
    Ok(())
}

/// Whether the scope `scope_id` was there to replace.
pub(super) async fn replace_scope(
    executor: impl PgExecutor<'_>,
    scope_id: &str,
    scope: &NewScope,
    actor: &str,
) -> Result<bool, Error> {
    let (anchor_type, anchor_id) = anchor(&scope.matches);
    let done = sqlx::query_file!(
        "src/budget_scope/queries/replace_scope.sql",
        scope_id,
        scope.scope_id,
        scope.budget_id,
        anchor_type,
        anchor_id,
        Json(&scope.matches) as _,
        &group_by(scope),
        actor
    )
    .execute(executor)
    .await?;
    Ok(done.rows_affected() == 1)
}

/// What each deleted scope matched.
pub(super) async fn delete_scopes(
    executor: impl PgExecutor<'_>,
    scope_ids: &[String],
) -> Result<Vec<ScopeMatch>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/budget_scope/queries/delete_scopes.sql", scope_ids)
            .fetch_all(executor)
            .await?
            .into_iter()
            .map(|Json(matches)| matches)
            .collect(),
    )
}

/// The organization of the team `team_id`, `None` when no such team exists.
pub(super) async fn team_organization(
    executor: impl PgExecutor<'_>,
    team_id: &str,
) -> Result<Option<Option<String>>, Error> {
    Ok(
        sqlx::query_file_scalar!("src/budget_scope/queries/team_organization.sql", team_id)
            .fetch_optional(executor)
            .await?,
    )
}

/// Which `LiteLLM_DailyTeamSpend` rows to sum, over the days `[start, end)` as ISO dates. An
/// absent filter keeps every row, and `untagged` keeps rows that name no AI tool.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpendFilter {
    pub start: String,
    pub end: String,
    pub team_ids: Option<Vec<String>>,
    pub org_id: Option<String>,
    pub user_ids: Option<Vec<String>>,
    pub ai_tools: Option<Vec<String>>,
    pub excluded_users: Vec<String>,
    pub untagged: bool,
}

/// What one member spent through one AI tool.
#[macro_rules_attribute::apply(crate::db_row)]
#[derive(Serialize)]
pub struct ScopeSpend {
    pub ai_tool: String,
    pub user_id: String,
    pub spend: f64,
    pub total_requests: i64,
    pub successful_requests: i64,
    pub failed_requests: i64,
    pub total_tokens: i64,
}

pub(super) async fn scope_spend(
    executor: impl PgExecutor<'_>,
    filter: &SpendFilter,
) -> Result<Vec<ScopeSpend>, Error> {
    Ok(sqlx::query_file_as!(
        ScopeSpend,
        "src/budget_scope/queries/scope_spend.sql",
        filter.start,
        filter.end,
        filter.team_ids.as_deref(),
        filter.org_id.as_deref(),
        filter.user_ids.as_deref(),
        filter.ai_tools.as_deref(),
        &filter.excluded_users,
        filter.untagged
    )
    .fetch_all(executor)
    .await?)
}

/// Which `LiteLLM_DailyUserSpend` rows of one user's own keys, those of no team and no
/// project, to sum over the days `[start, end)` as ISO dates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PersonalSpendFilter {
    pub start: String,
    pub end: String,
    pub user_id: String,
    pub ai_tools: Option<Vec<String>>,
    pub untagged: bool,
}

pub(super) async fn personal_spend(
    executor: impl PgExecutor<'_>,
    filter: &PersonalSpendFilter,
) -> Result<Vec<ScopeSpend>, Error> {
    Ok(sqlx::query_file_as!(
        ScopeSpend,
        "src/budget_scope/queries/personal_spend.sql",
        filter.start,
        filter.end,
        filter.user_id,
        filter.ai_tools.as_deref(),
        filter.untagged
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use std::error::Error as StdError;

    use litellm_budget_scopes::{GroupBy, ScopeMatch};
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};

    use super::{
        SpendFilter, delete_scopes, find_scope, insert_scope, insert_scope_budget, replace_scope,
        scope_spend, scopes_of_team,
    };
    use crate::budget_scope::repository::{NewScope, ScopeLimit};
    use crate::test_support::database_pool;

    fn scope(scope_id: &str, matches: serde_json::Value, group_by: Vec<GroupBy>) -> NewScope {
        NewScope {
            scope_id: scope_id.to_owned(),
            budget_id: "scope-queries-budget".to_owned(),
            matches: serde_json::from_value::<ScopeMatch>(matches).unwrap(),
            group_by,
        }
    }

    async fn budget(tx: &mut Transaction<'_, Postgres>) -> Result<(), litellm_db::Error> {
        let limit = ScopeLimit {
            max_budget: 5.0,
            budget_duration: "1mo".to_owned(),
        };
        insert_scope_budget(&mut **tx, "scope-queries-budget", &limit, "db-query-test").await
    }

    async fn daily_spend(
        tx: &mut Transaction<'_, Postgres>,
        (date, user_id, ai_tool, spend): (&str, &str, &str, f64),
    ) -> Result<(), sqlx::Error> {
        #[expect(
            clippy::disallowed_methods,
            reason = "Fixture inserts are outside the compile-checked query set"
        )]
        let result = sqlx::query(
            r#"
            INSERT INTO "LiteLLM_DailyTeamSpend" (
                id, team_id, user_id, ai_tool, date, api_key, spend, api_requests,
                successful_requests, prompt_tokens, completion_tokens, updated_at
            )
            VALUES (gen_random_uuid()::text, 'scope-queries-team', $2, $3, $1, 'key', $4, 1, 1, 3, 4,
                    CURRENT_TIMESTAMP)
            "#,
        )
        .bind(date)
        .bind(user_id)
        .bind(ai_tool)
        .bind(spend)
        .execute(&mut **tx)
        .await;
        result.map(|_| ())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_team_reads_its_own_scopes_and_its_organizations_with_their_limit(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        budget(&mut tx).await?;
        let own = serde_json::json!({"team_id": ["scope-queries-team"], "ai_tool": ["codex"]});
        let org =
            serde_json::json!({"team_id": ["scope-queries-team"], "org_id": ["scope-queries-org"]});
        let other = serde_json::json!({"team_id": ["scope-queries-other"]});
        insert_scope(
            &mut *tx,
            &scope("scope-queries-own", own, vec![GroupBy::UserId]),
            "t",
        )
        .await?;
        insert_scope(&mut *tx, &scope("scope-queries-org", org, vec![]), "t").await?;
        insert_scope(&mut *tx, &scope("scope-queries-other", other, vec![]), "t").await?;

        let found =
            scopes_of_team(&mut *tx, "scope-queries-team", Some("scope-queries-org")).await?;

        assert_eq!(
            serde_json::to_value(&found)?,
            serde_json::json!([
                {
                    "scope_id": "scope-queries-org",
                    "budget_id": "scope-queries-budget",
                    "match": {"team_id": ["scope-queries-team"], "org_id": ["scope-queries-org"]},
                    "group_by": [],
                    "max_budget": 5.0,
                    "budget_duration": "1mo",
                },
                {
                    "scope_id": "scope-queries-own",
                    "budget_id": "scope-queries-budget",
                    "match": {"team_id": ["scope-queries-team"], "ai_tool": ["codex"]},
                    "group_by": ["user_id"],
                    "max_budget": 5.0,
                    "budget_duration": "1mo",
                },
            ])
        );
        Ok(())
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_replaced_scope_is_found_under_its_new_id_until_it_is_deleted(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        budget(&mut tx).await?;
        let before = serde_json::json!({"team_id": ["scope-queries-team"], "ai_tool": ["codex"]});
        let after = serde_json::json!({"team_id": ["scope-queries-team"], "ai_tool": ["cursor"]});
        insert_scope(&mut *tx, &scope("scope-queries-old", before, vec![]), "t").await?;

        let replacement = scope("scope-queries-new", after.clone(), vec![]);
        let replaced = replace_scope(&mut *tx, "scope-queries-old", &replacement, "t").await?;
        let old = find_scope(&mut *tx, "scope-queries-old").await?;
        let new = find_scope(&mut *tx, "scope-queries-new")
            .await?
            .map(|found| found.matches);
        let deleted = delete_scopes(&mut *tx, &["scope-queries-new".to_owned()]).await?;
        let gone = find_scope(&mut *tx, "scope-queries-new").await?;

        assert_eq!(
            (
                replaced,
                old,
                serde_json::to_value(&new)?,
                serde_json::to_value(&deleted)?,
                gone
            ),
            (true, None, after.clone(), serde_json::json!([after]), None)
        );
        Ok(())
    }

    #[rstest]
    #[case::every_row(None, None, vec![], true, 7.0)]
    #[case::one_tool(Some(vec!["codex".to_owned()]), None, vec![], false, 3.0)]
    #[case::one_member(None, Some(vec!["alice".to_owned()]), vec![], true, 5.0)]
    #[case::tagged_rows_only(None, None, vec![], false, 3.0)]
    #[case::without_overridden_members(None, None, vec!["bob".to_owned()], true, 5.0)]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_scopes_spend_is_the_daily_spend_of_its_window_that_it_matches(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
        #[case] ai_tools: Option<Vec<String>>,
        #[case] user_ids: Option<Vec<String>>,
        #[case] excluded_users: Vec<String>,
        #[case] untagged: bool,
        #[case] expected: f64,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        daily_spend(&mut tx, ("2026-12-03", "alice", "codex", 1.0)).await?;
        daily_spend(&mut tx, ("2026-12-04", "bob", "codex", 2.0)).await?;
        daily_spend(&mut tx, ("2026-12-04", "alice", "", 4.0)).await?;
        daily_spend(&mut tx, ("2026-12-05", "alice", "codex", 8.0)).await?;
        let filter = SpendFilter {
            start: "2026-12-03".to_owned(),
            end: "2026-12-05".to_owned(),
            team_ids: Some(vec!["scope-queries-team".to_owned()]),
            org_id: None,
            user_ids,
            ai_tools,
            excluded_users,
            untagged,
        };

        let spent: f64 = scope_spend(&mut *tx, &filter)
            .await?
            .iter()
            .map(|row| row.spend)
            .sum();

        assert!((spent - expected).abs() < 1e-9, "{spent}");
        Ok(())
    }
}
