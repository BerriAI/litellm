use std::{
    env,
    process::{Command, ExitCode},
};

use litellm_db_testing::{Error, MigratedPostgres};
use sqlx::Executor;

#[path = "sqlx-prepare/activity.rs"]
mod activity;
#[path = "sqlx-prepare/filters.rs"]
mod filters;

#[tokio::main]
async fn main() -> Result<ExitCode, Error> {
    let check = env::args().any(|arg| arg == "--check");
    if !activity::prepare(check).map_err(Error::Prepare)?
        || !filters::prepare(check).map_err(Error::Prepare)?
    {
        return Ok(ExitCode::FAILURE);
    }
    if env::args().any(|arg| arg == "--queries-only") {
        return Ok(ExitCode::SUCCESS);
    }
    let postgres = MigratedPostgres::start().await?;
    add_legacy_team_spend_key(&postgres).await?;
    add_spend_views(&postgres).await?;
    postgres.pool().execute(concat!(
        "BEGIN; ",
        include_str!("../../../repositories/src/discovery/queries/stage.sql"),
        "; CREATE TABLE public.discovery_observed (LIKE pg_temp.discovery_observed INCLUDING ALL); COMMIT;"
    )).await?;
    let status = Command::new(env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()))
        .args(["sqlx", "prepare"])
        .args(env::args().skip(1))
        .args(["--", "--all-targets", "--all-features"])
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../repositories"))
        .env("DATABASE_URL", postgres.url())
        .env("SQLX_OFFLINE", "false")
        .status()
        .map_err(Error::Prepare)?;

    Ok(if status.success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

async fn add_legacy_team_spend_key(postgres: &MigratedPostgres) -> Result<(), Error> {
    postgres
        .pool()
        .execute(
            r#"ALTER TABLE "LiteLLM_DailyTeamSpend"
               ADD COLUMN IF NOT EXISTS user_id text NOT NULL DEFAULT '',
               ADD COLUMN IF NOT EXISTS ai_tool text NOT NULL DEFAULT '';
           CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_DailyTeamSpend_dimensions_key"
               ON "LiteLLM_DailyTeamSpend" (team_id, date, api_key, model, custom_llm_provider,
                   mcp_namespaced_tool_name, endpoint, user_id, ai_tool)"#,
        )
        .await?;
    Ok(())
}

async fn add_spend_views(postgres: &MigratedPostgres) -> Result<(), Error> {
    for view in [
        include_str!("../../../../../proxy/db/views/DailyTagSpend.sql"),
        include_str!("../../../../../proxy/db/views/Last30dKeysBySpend.sql"),
        include_str!("../../../../../proxy/db/views/Last30dModelsBySpend.sql"),
        include_str!("../../../../../proxy/db/views/MonthlyGlobalSpend.sql"),
        include_str!("../../../../../proxy/db/views/MonthlyGlobalSpendPerKey.sql"),
        include_str!("../../../../../proxy/db/views/MonthlyGlobalSpendPerUserPerKey.sql"),
    ] {
        postgres.pool().execute(view).await?;
    }
    Ok(())
}
