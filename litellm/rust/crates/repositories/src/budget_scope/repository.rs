//! The budget scope repository: the scopes a team's requests fall under, the admin writes on
//! them, and the daily spend a scope's counter is rebuilt from.

use litellm_budget_scopes::{GroupBy, ScopeMatch, ScopePolicy};
use litellm_db::Call;

use super::queries::{self, PersonalSpendFilter, ScopeSpend, SpendFilter};
use crate::{Database, Side, database::Connections};

const fn call(call_type: &'static str, table: &'static str, operation: &'static str) -> Call {
    Call {
        call_type,
        table: Some(table),
        operation: Some(operation),
    }
}

const SCOPES: &str = "LiteLLM_BudgetScope";
const FIND_SCOPE: Call = call("find_budget_scope", SCOPES, "find_unique");
const FIND_SCOPES: Call = call("find_budget_scopes", SCOPES, "find_many");
const CREATE_SCOPE: Call = call("create_budget_scope", SCOPES, "create");
const REPLACE_SCOPE: Call = call("replace_budget_scope", SCOPES, "update");
const DELETE_SCOPES: Call = call("delete_budget_scopes", SCOPES, "delete_many");
const TEAM_ORGANIZATION: Call = call("find_team_organization", "LiteLLM_TeamTable", "find_unique");
const SCOPE_SPEND: Call = call("budget_scope_spend", "LiteLLM_DailyTeamSpend", "group_by");
const PERSONAL_SPEND: Call = call(
    "budget_scope_personal_spend",
    "LiteLLM_DailyUserSpend",
    "group_by",
);

/// A budget's limit and the window it resets on.
#[derive(Clone, Debug, PartialEq)]
pub struct ScopeLimit {
    pub max_budget: f64,
    pub budget_duration: String,
}

/// A scope to store, pointing at the budget `budget_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewScope {
    pub scope_id: String,
    pub budget_id: String,
    pub matches: ScopeMatch,
    pub group_by: Vec<GroupBy>,
}

/// Reads and writes `LiteLLM_BudgetScope`. Reads go to the writer, so an admin's change is seen
/// by the next request.
pub struct BudgetScopeRepository {
    database: Database,
}

impl BudgetScopeRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    pub async fn find(&self, scope_id: &str) -> Result<Option<ScopePolicy>, litellm_db::Error> {
        self.database
            .run(FIND_SCOPE, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::find_scope(session.executor(), scope_id).await
            })
            .await
    }

    /// The scopes a request of `team_id` in `org_id` can fall under.
    pub async fn of_team(
        &self,
        team_id: &str,
        org_id: Option<&str>,
    ) -> Result<Vec<ScopePolicy>, litellm_db::Error> {
        self.database
            .run(FIND_SCOPES, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::scopes_of_team(session.executor(), team_id, org_id).await
            })
            .await
    }

    /// The scopes of the user `user_id` that a request on one of their keys with no team can
    /// fall under.
    pub async fn of_user(&self, user_id: &str) -> Result<Vec<ScopePolicy>, litellm_db::Error> {
        self.database
            .run(FIND_SCOPES, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::scopes_of_user(session.executor(), user_id).await
            })
            .await
    }

    pub async fn of_budget(&self, budget_id: &str) -> Result<Vec<ScopePolicy>, litellm_db::Error> {
        self.database
            .run(FIND_SCOPES, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::scopes_of_budget(session.executor(), budget_id).await
            })
            .await
    }

    /// Every scope, or those that name `team_id` and are anchored on `org_id` when given.
    pub async fn list(
        &self,
        team_id: Option<&str>,
        org_id: Option<&str>,
    ) -> Result<Vec<ScopePolicy>, litellm_db::Error> {
        self.database
            .run(FIND_SCOPES, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::list_scopes(session.executor(), team_id, org_id).await
            })
            .await
    }

    /// The organization of the team `team_id`, `None` when no such team exists.
    pub async fn team_organization(
        &self,
        team_id: &str,
    ) -> Result<Option<Option<String>>, litellm_db::Error> {
        self.database
            .run(TEAM_ORGANIZATION, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::team_organization(session.executor(), team_id).await
            })
            .await
    }

    /// Stores `scope`, first creating its budget with `new_budget` when the scope brings its own
    /// limit. Both rows are written or neither is.
    pub async fn create(
        &self,
        scope: &NewScope,
        new_budget: Option<&ScopeLimit>,
        actor: &str,
    ) -> Result<(), litellm_db::Error> {
        self.database
            .run(CREATE_SCOPE, || async {
                self.database
                    .transaction(async |transaction| {
                        if let Some(limit) = new_budget {
                            transaction
                                .with(Side::Writer, async |db| {
                                    queries::insert_scope_budget(db, &scope.budget_id, limit, actor)
                                        .await
                                })
                                .await?;
                        }
                        transaction
                            .with(Side::Writer, async |db| {
                                queries::insert_scope(db, scope, actor).await
                            })
                            .await
                    })
                    .await
            })
            .await
    }

    /// Replaces the scope `scope_id` with `scope`, which may carry a new id so its counters start
    /// over, and sets its budget to `limit` when given. Answers whether the scope was there.
    pub async fn replace(
        &self,
        scope_id: &str,
        scope: &NewScope,
        limit: Option<&ScopeLimit>,
        actor: &str,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(REPLACE_SCOPE, || async {
                self.database
                    .transaction(async |transaction| {
                        if let Some(limit) = limit {
                            transaction
                                .with(Side::Writer, async |db| {
                                    queries::update_scope_budget(db, &scope.budget_id, limit, actor)
                                        .await
                                })
                                .await?;
                        }
                        transaction
                            .with(Side::Writer, async |db| {
                                queries::replace_scope(db, scope_id, scope, actor).await
                            })
                            .await
                    })
                    .await
            })
            .await
    }

    /// Deletes the scopes `scope_ids` and answers what each one matched.
    pub async fn delete(&self, scope_ids: &[String]) -> Result<Vec<ScopeMatch>, litellm_db::Error> {
        self.database
            .run(DELETE_SCOPES, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::delete_scopes(session.executor(), scope_ids).await
            })
            .await
    }

    /// The spend `filter` selects, one row per AI tool and member.
    pub async fn spend(&self, filter: &SpendFilter) -> Result<Vec<ScopeSpend>, litellm_db::Error> {
        self.database
            .run(SCOPE_SPEND, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::scope_spend(session.executor(), filter).await
            })
            .await
    }

    /// The spend on one user's own keys that `filter` selects, one row per AI tool.
    pub async fn personal_spend(
        &self,
        filter: &PersonalSpendFilter,
    ) -> Result<Vec<ScopeSpend>, litellm_db::Error> {
        self.database
            .run(PERSONAL_SPEND, || async {
                let mut session = self.database.open_session(Side::Writer).await?;
                queries::personal_spend(session.executor(), filter).await
            })
            .await
    }
}
