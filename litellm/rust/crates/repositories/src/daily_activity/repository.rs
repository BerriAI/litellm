use super::queries;
use crate::{Database, RawJson, Side, database::DefaultSchema};
use litellm_db::{Call, Error};
use std::collections::BTreeSet;

pub struct DailyActivityRepository {
    database: Database,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray, strum::EnumString, strum::AsRefStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ActivitySource {
    User,
    Team,
    Tag,
    Organization,
    Customer,
    CustomerByTeam,
    Member,
    Agent,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray, strum::EnumString, strum::AsRefStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ActivityRollup {
    Grouped,
    Entities,
    Guardrails,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray, strum::EnumString, strum::AsRefStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum ActivityExport {
    Daily,
    DailyWithKeys,
    DailyWithModels,
    DailyWithUsers,
}

#[derive(Clone, Copy)]
pub struct ActivityScope<'a> {
    pub source: ActivitySource,
    pub start: &'a str,
    pub end: &'a str,
    pub ids: Option<&'a [String]>,
    pub excluded: &'a [String],
    pub keys: Option<&'a [String]>,
    pub filters: &'a serde_json::value::RawValue,
}

#[derive(Clone, Copy)]
pub struct ActivityExportPage<'a> {
    pub kind: ActivityExport,
    pub after: Option<(&'a str, &'a str, &'a str)>,
    pub limit: i64,
    pub redact: Option<&'a [String]>,
}

#[derive(Default)]
pub struct ActivityPages {
    pub pages: Vec<(Option<String>, Vec<u8>)>,
    pub api_keys: BTreeSet<String>,
    pub entity_ids: BTreeSet<String>,
}

impl DailyActivityRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn report_rows(
        &self,
        scope: ActivityScope<'_>,
        kind: ActivityRollup,
        limit: i64,
        page_dates: Option<(&str, &str)>,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(
                scope.source.read(kind == ActivityRollup::Guardrails),
                || async {
                    self.database
                        .query(side, DefaultSchema::SearchPath, async |db| {
                            queries::report_rows(db, scope, kind, limit, page_dates).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn report_pages(
        &self,
        scope: ActivityScope<'_>,
        kind: ActivityRollup,
        limit: i64,
        side: Side,
    ) -> Result<ActivityPages, Error> {
        self.database
            .run(
                scope.source.read(kind == ActivityRollup::Guardrails),
                || async {
                    if kind == ActivityRollup::Guardrails {
                        self.database
                            .recoverable_query(side, DefaultSchema::SearchPath, async |db| {
                                queries::report_pages(db, scope, kind, limit).await
                            })
                            .await
                    } else {
                        self.database
                            .query(side, DefaultSchema::SearchPath, async |db| {
                                queries::report_pages(db, scope, kind, limit).await
                            })
                            .await
                    }
                },
            )
            .await
    }

    pub async fn daily_count(&self, scope: ActivityScope<'_>, side: Side) -> Result<i64, Error> {
        self.database
            .run(
                Call {
                    call_type: "count",
                    table: Some(scope.source.table()),
                    operation: None,
                },
                || async {
                    self.database
                        .query(side, DefaultSchema::Public, async |db| {
                            queries::daily_count(db, scope).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn daily_page(
        &self,
        scope: ActivityScope<'_>,
        limit: i64,
        offset: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(
                Call {
                    call_type: "find_many",
                    table: Some(scope.source.table()),
                    operation: None,
                },
                || async {
                    self.database
                        .query(side, DefaultSchema::Public, async |db| {
                            queries::daily_page(db, scope, limit, offset).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn key_page(
        &self,
        scope: ActivityScope<'_>,
        limit: i64,
        offset: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::key_page(db, scope, limit, offset).await
                    })
                    .await
            })
            .await
    }

    pub async fn user_page(
        &self,
        scope: ActivityScope<'_>,
        limit: i64,
        offset: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::user_page(db, scope, limit, offset).await
                    })
                    .await
            })
            .await
    }

    pub async fn search_keys(
        &self,
        scope: ActivityScope<'_>,
        search: &str,
        limit: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::search_keys(db, scope, search, limit).await
                    })
                    .await
            })
            .await
    }

    pub async fn top_keys_for_model(
        &self,
        scope: ActivityScope<'_>,
        by_group: bool,
        model: &str,
        limit: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::top_keys_for_model(db, scope, by_group, model, limit).await
                    })
                    .await
            })
            .await
    }

    pub async fn cache_leakage(
        &self,
        scope: ActivityScope<'_>,
        limit: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::cache_leakage(db, scope, limit).await
                    })
                    .await
            })
            .await
    }

    pub async fn customer_teams(
        &self,
        scope: ActivityScope<'_>,
        row_ids: Option<&[String]>,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::customer_teams(db, scope, row_ids).await
                    })
                    .await
            })
            .await
    }

    pub async fn customer_rows(
        &self,
        scope: ActivityScope<'_>,
        offset: i64,
        limit: i64,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::customer_rows(db, scope, offset, limit).await
                    })
                    .await
            })
            .await
    }

    pub async fn export_daily(
        &self,
        scope: ActivityScope<'_>,
        page: ActivityExportPage<'_>,
        side: Side,
    ) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(scope.source.read(false), || async {
                self.database
                    .query(side, DefaultSchema::SearchPath, async |db| {
                        queries::export_daily(db, scope, page).await
                    })
                    .await
            })
            .await
    }
}

impl ActivitySource {
    fn read(self, guardrail: bool) -> Call {
        Call {
            call_type: "daily_activity_query",
            table: Some(if guardrail {
                "LiteLLM_DailyGuardrailUsageUnits"
            } else {
                self.table()
            }),
            operation: None,
        }
    }

    fn table(self) -> &'static str {
        match self {
            Self::User => "LiteLLM_DailyUserSpend",
            Self::Team => "LiteLLM_DailyTeamSpend",
            Self::Organization => "LiteLLM_DailyOrganizationSpend",
            Self::Agent => "LiteLLM_DailyAgentSpend",
            Self::Member => "LiteLLM_DailyCustomerMemberSpend",
            Self::Tag => "LiteLLM_DailyTagSpend",
            Self::Customer | Self::CustomerByTeam => "LiteLLM_DailyEndUserSpend",
        }
    }
}
