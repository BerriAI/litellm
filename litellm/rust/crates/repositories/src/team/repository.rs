//! The team repository: one team by id, or the teams sharing an alias, each with its model aliases, read when the auth
//! cache misses, the rosters of an organization's teams, and the insert `team_id_upsert` makes for a team no row has.

use jiff::Timestamp;
use litellm_db::Call;

use super::queries::{self, Team, TeamRoster};
use crate::database::DefaultSchema;
use crate::{Database, Inserted, Side, database::Connections};

const FIND_TEAM: Call = Call {
    call_type: "_get_team_db_check",
    table: None,
    operation: None,
};

const FIND_TEAMS_BY_ALIAS: Call = Call {
    call_type: "get_team_object_by_alias",
    table: None,
    operation: None,
};

const FIND_ORGANIZATION_TEAMS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_TeamTable"),
    operation: Some("find_many"),
};

const CREATE_TEAM: Call = Call {
    call_type: "create",
    table: Some("LiteLLM_TeamTable"),
    operation: Some("insert"),
};

/// A team to create under `team_id_upsert`, with what `new_team` takes from `default_team_params` and
/// `default_team_settings` for a request that names only the id. The host resolves them, the reset time of
/// `budget_duration` included. `None` leaves the column at what `new_team` stores for it.
#[derive(Clone, Debug, Default)]
pub struct NewTeam {
    pub team_id: String,
    pub organization_id: Option<String>,
    pub max_budget: Option<f64>,
    pub budget_duration: Option<String>,
    pub budget_reset_at: Option<Timestamp>,
    pub tpm_limit: Option<i64>,
    pub rpm_limit: Option<i64>,
    pub team_member_permissions: Option<Vec<String>>,
    pub access_group_ids: Option<Vec<String>>,
}

/// What a team insert stored: the team, or the one a concurrent writer stored first, and the access groups whose
/// teams the insert reconciled, whose caches the host drops once it returns.
#[derive(Clone, Debug, PartialEq)]
pub struct InsertedTeam {
    pub team: Inserted<Team>,
    pub access_groups: Vec<String>,
}

/// Reads `LiteLLM_TeamTable` joined to the team's `LiteLLM_ModelTable` aliases.
pub struct TeamRepository {
    database: Database,
}

impl TeamRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// The team `team_id`, or `None` when no row has that id.
    pub async fn find_with_model_aliases(
        &self,
        team_id: &str,
        side: Side,
    ) -> Result<Option<Team>, litellm_db::Error> {
        self.database
            .run(FIND_TEAM, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_team(db, team_id).await
                    })
            })
            .await
    }

    /// Up to two teams named `alias`, so the caller can refuse an alias two teams share.
    pub async fn find_up_to_two_by_alias(
        &self,
        alias: &str,
    ) -> Result<Vec<Team>, litellm_db::Error> {
        self.database
            .run(FIND_TEAMS_BY_ALIAS, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find_teams_by_alias(db, alias).await
                    })
            })
            .await
    }

    /// The roster of every team of `organization_id`, in no particular order.
    pub async fn rosters_of_organization(
        &self,
        organization_id: &str,
        side: Side,
    ) -> Result<Vec<TeamRoster>, litellm_db::Error> {
        self.database
            .run(FIND_ORGANIZATION_TEAMS, || {
                self.database
                    .query(side, DefaultSchema::Public, async |db| {
                        queries::find_organization_team_rosters(db, organization_id).await
                    })
            })
            .await
    }

    /// Creates `team` as `new_team` does for a proxy admin under `team_id_upsert`, in one transaction: the row,
    /// then, under the team's advisory lock, each access group's `assigned_team_ids` reconciled with the team's
    /// `access_group_ids`, as `reconcile_team_access_group_membership` does. A team id a concurrent writer stored
    /// first gets that team, and nothing else is written.
    pub async fn insert(&self, team: &NewTeam) -> Result<InsertedTeam, litellm_db::Error> {
        self.database
            .run(CREATE_TEAM, || async {
                self.database
                    .transaction(async |transaction| insert_once(transaction, team).await)
                    .await
            })
            .await
    }

    pub async fn record_by_team_id(
        &self,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_team_id(db, team_id).await
                    })
            })
            .await
    }

    pub async fn count_records(&self, side: crate::Side) -> Result<i64, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("count"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_in(
        &self,
        team_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_in(db, team_id_in).await
                    })
            })
            .await
    }

    pub async fn records(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records(db).await
                    })
            })
            .await
    }

    pub async fn records_by_organization_id_in_with_model(
        &self,
        organization_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id_in_with_model(db, organization_id_in)
                            .await
                    })
            })
            .await
    }

    pub async fn records_with_model(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_with_model(db).await
                    })
            })
            .await
    }

    pub async fn records_by_team_alias_asc_take_skip(
        &self,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_alias_asc_take_skip(db, take, skip).await
                    })
            })
            .await
    }

    pub async fn record_by_team_id_with_model_and_object_permission_and_organization(
        &self,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_unique"),
        };
        self.database.run(READ, || self.database.query(side, crate::database::DefaultSchema::Public,
                async |db| queries::record_by_team_id_with_model_and_object_permission_and_organization(db, team_id).await)).await
    }

    pub async fn first_record_by_team_id(
        &self,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_first",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_first"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::first_record_by_team_id(db, team_id).await
                    })
            })
            .await
    }

    pub async fn records_by_team_id_in_with_model(
        &self,
        team_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_id_in_with_model(db, team_id_in).await
                    })
            })
            .await
    }

    pub async fn records_by_created_at_desc_take(
        &self,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_created_at_desc_take(db, take).await
                    })
            })
            .await
    }

    pub async fn record_by_team_id_with_model(
        &self,
        team_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_team_id_with_model(db, team_id).await
                    })
            })
            .await
    }

    pub async fn records_take(
        &self,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_take(db, take).await
                    })
            })
            .await
    }

    pub async fn records_by_team_alias(
        &self,
        team_alias: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_team_alias(db, team_alias).await
                    })
            })
            .await
    }

    pub async fn records_by_organization_id_in(
        &self,
        organization_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_organization_id_in(db, organization_id_in).await
                    })
            })
            .await
    }

    pub async fn update_models_by_team_id(
        &self,
        team_id: &str,
        models: &[String],
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_models_by_team_id(db, team_id, models).await,
                )
            })
            .await
    }

    pub async fn delete_by_team_id(
        &self,
        team_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_team_id(db, team_id).await,
                )
            })
            .await
    }

    pub async fn update_members_by_team_id(
        &self,
        team_id: &str,
        members: &[String],
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_members_by_team_id(db, team_id, members).await,
                )
            })
            .await
    }

    pub async fn update_metadata_by_team_id(
        &self,
        team_id: &str,
        metadata: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_metadata_by_team_id(db, team_id, metadata).await,
                )
            })
            .await
    }

    pub async fn update_updated_at_by_team_id(
        &self,
        team_id: &str,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_updated_at_by_team_id(db, team_id, updated_at).await,
                )
            })
            .await
    }

    pub async fn update_models_by_team_id_with_model_object_permission(
        &self,
        team_id: &str,
        models: &[String],
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_models_by_team_id_with_model_object_permission(
                            db, team_id, models,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_team_member_permissions_by_team_id(
        &self,
        team_id: &str,
        team_member_permissions: &[String],
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_team_member_permissions_by_team_id(
                            db,
                            team_id,
                            team_member_permissions,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn update_rows_object_permission_id_by_team_id(
        &self,
        team_id: &str,
        object_permission_id: Option<&str>,
    ) -> Result<u64, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_rows_object_permission_id_by_team_id(
                            db,
                            team_id,
                            object_permission_id,
                        )
                        .await
                    },
                )
            })
            .await
    }
    pub async fn app_resource_page(
        &self,
        skip: i64,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::app_resource_page(db, skip, take).await
                    })
            })
            .await
    }
    pub async fn teams_with_member(
        &self,
        member_filter: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::teams_with_member(db, member_filter).await,
                )
            })
            .await
    }

    pub async fn append_models(
        &self,
        models: &[String],
        team_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::append_models(db, models, team_id).await,
                )
            })
            .await
    }
    pub async fn scim_teams(
        &self,
        team_alias: Option<&str>,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::scim_teams(db, team_alias, take, skip).await
                    })
            })
            .await
    }

    pub async fn count_scim_teams(
        &self,
        team_alias: Option<&str>,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_scim_teams(db, team_alias).await
                    })
            })
            .await
    }
    pub async fn teams_listing_model(
        &self,
        model_name: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::teams_listing_model(db, model_name).await,
                )
            })
            .await
    }

    pub async fn lock_team_allowlist(
        &self,
        team_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_team_allowlist(db, team_id).await,
                )
            })
            .await
    }

    pub async fn lock_team_allowlists(
        &self,
        model_name: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_team_allowlists(db, model_name).await,
                )
            })
            .await
    }

    pub async fn lock_for_agent_grant(
        &self,
        team_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_for_agent_grant(db, team_id).await,
                )
            })
            .await
    }

    pub async fn link_agent_grant(
        &self,
        permission_id: &str,
        team_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::link_agent_grant(db, permission_id, team_id).await,
                )
            })
            .await
    }
    pub async fn increment_spend(
        &self,
        team_id: &str,
        cost: f64,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::increment_spend(db, team_id, cost).await,
                )
            })
            .await
    }
    pub async fn lock_organization_teams(
        &self,
        organization_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_organization_teams(db, organization_id).await,
                )
            })
            .await
    }

    pub async fn delete_for_organization(
        &self,
        organization_id: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_for_organization(db, organization_id).await,
                )
            })
            .await
    }
    pub async fn window_limits_page(
        &self,
        cursor: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::window_limits_page(db, cursor, take).await,
                )
            })
            .await
    }

    pub async fn current_window_limits(
        &self,
        row_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::current_window_limits(db, row_id).await,
                )
            })
            .await
    }

    pub async fn compare_window_limits(
        &self,
        row_id: &str,
        expected_json: &str,
        updated_json: &str,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "execute_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::compare_window_limits(db, row_id, expected_json, updated_json)
                            .await
                    },
                )
            })
            .await
    }

    pub async fn reset_spend_page(
        &self,
        rows: &serde_json::value::RawValue,
        guarded: bool,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update_many"),
        };
        let (call, schema) = if guarded {
            (
                litellm_db::Call {
                    call_type: "execute_raw",
                    table: None,
                    operation: None,
                },
                crate::database::DefaultSchema::SearchPath,
            )
        } else {
            (CALL, crate::database::DefaultSchema::Public)
        };
        self.database
            .run(call, || {
                self.database
                    .query(crate::Side::Writer, schema, async |db| {
                        queries::reset_spend_page(db, rows).await
                    })
            })
            .await
    }
    pub async fn global_reset_teams(
        &self,
        after: &str,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::global_reset_teams(db, after, take).await,
                )
            })
            .await
    }

    pub async fn lock_teams_for_global_reset(&self) -> Result<(), litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_teams_for_global_reset(db).await,
                )
            })
            .await
    }

    pub async fn reset_all_team_spend(&self) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::reset_all_team_spend(db).await,
                )
            })
            .await
    }
    pub async fn record_by_linked_model(
        &self,
        model_id: i32,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_linked_model(db, model_id).await
                    })
            })
            .await
    }

    pub async fn append_member(
        &self,
        team_id: &str,
        user_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::append_member(db, team_id, user_id).await,
                )
            })
            .await
    }
    pub async fn lock_teams_for_delete(
        &self,
        teams: &[String],
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_teams_for_delete(db, teams).await,
                )
            })
            .await
    }

    pub async fn remove_selected_teams(&self, teams: &[String]) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_selected_teams(db, teams).await,
                )
            })
            .await
    }

    pub async fn due_for_reset(
        &self,
        reset_at: chrono::DateTime<chrono::Utc>,
        take: Option<i32>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::due_for_reset(db, reset_at, take).await
                    })
            })
            .await
    }

    pub async fn insert_team_if_new(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_team_if_new(db, values).await,
                )
            })
            .await
    }

    pub async fn upsert_team(
        &self,
        insert_values: &serde_json::value::RawValue,
        changes: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "upsert",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("upsert"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::upsert_team(db, insert_values, changes).await,
                )
            })
            .await
    }
    pub async fn check_group_membership(
        &self,
        group_id: &str,
        stored: &[String],
        requested: &[String],
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| {
                        queries::check_group_membership(db, group_id, stored, requested).await
                    },
                )
            })
            .await
    }

    pub async fn assigned_teams(
        &self,
        team_ids: &[String],
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::assigned_teams(db, team_ids).await,
                )
            })
            .await
    }

    pub async fn lock_assigned_teams(
        &self,
        team_ids: &[String],
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_assigned_teams(db, team_ids).await,
                )
            })
            .await
    }

    pub async fn teams_for_groups(
        &self,
        group_ids: &[String],
        team_ids: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::teams_for_groups(db, group_ids, team_ids).await
                    })
            })
            .await
    }

    pub async fn replace_team_groups(
        &self,
        team_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::replace_team_groups(db, team_id, changes).await,
                )
            })
            .await
    }
    pub async fn model_alias_warnings(
        &self,
        aliases: &[String],
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::model_alias_warnings(db, aliases, take).await
                    })
            })
            .await
    }
    pub async fn callback_metadata(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::callback_metadata(db).await
                    })
            })
            .await
    }
    pub async fn count_roster(
        &self,
        team_id: &str,
        filters: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::count_roster(db, team_id, filters).await,
                )
            })
            .await
    }

    pub async fn roster_page(
        &self,
        input: RosterPageParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::roster_page(db, input).await,
                )
            })
            .await
    }
    pub async fn admin_teams_and_keys(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::admin_teams_and_keys(db).await,
                )
            })
            .await
    }

    pub async fn team_aliases(
        &self,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "group_by",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("group_by"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::team_aliases(db).await
                    })
            })
            .await
    }

    pub async fn count_listed_teams(
        &self,
        criteria: &serde_json::value::RawValue,
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_listed_teams(db, criteria).await
                    })
            })
            .await
    }

    pub async fn listed_teams(
        &self,
        criteria: &serde_json::value::RawValue,
        ordering: &[String],
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::listed_teams(db, criteria, ordering, take, skip).await
                    })
            })
            .await
    }

    pub async fn team_suggestions(
        &self,
        criteria: &serde_json::value::RawValue,
        ordering: &[String],
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::team_suggestions(db, criteria, ordering, take, skip).await
                    })
            })
            .await
    }

    pub async fn sorted_team_ids(
        &self,
        criteria: &serde_json::value::RawValue,
        sort_key: &str,
        take: i64,
        skip: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::sorted_team_ids(db, criteria, sort_key, take, skip).await,
                )
            })
            .await
    }
    pub async fn patch_scim_team(
        &self,
        team_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::patch_scim_team(db, team_id, changes).await,
                )
            })
            .await
    }

    pub async fn permission_page(
        &self,
        cursor: Option<&str>,
        take: i64,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::permission_page(db, cursor, take).await
                    })
            })
            .await
    }

    pub async fn set_member_permissions(
        &self,
        rows: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_member_permissions(db, rows).await,
                )
            })
            .await
    }

    pub async fn set_blocked(
        &self,
        team_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::set_blocked(db, team_id, changes).await,
                )
            })
            .await
    }
    pub async fn delete_rows_by_team_id_in(
        &self,
        team_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_rows_by_team_id_in(db, team_ids).await,
                )
            })
            .await
    }
    pub async fn replace_roster(
        &self,
        team_id: &str,
        members: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::replace_roster(db, team_id, members).await,
                )
            })
            .await
    }

    pub async fn roster_under_advisory_lock(
        &self,
        team_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::roster_under_advisory_lock(db, team_id).await,
                )
            })
            .await
    }
    pub async fn organization_allocations(
        &self,
        organization_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::organization_allocations(db, organization_id).await
                    })
            })
            .await
    }

    pub async fn lock_org_team_allocation(
        &self,
        organization_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_org_team_allocation(db, organization_id).await,
                )
            })
            .await
    }

    pub async fn current_org_allocations(
        &self,
        organization_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::current_org_allocations(db, organization_id).await,
                )
            })
            .await
    }

    pub async fn create_team(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_team(db, values).await,
                )
            })
            .await
    }

    pub async fn lock_team_access_groups(
        &self,
        team_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_team_access_groups(db, team_id).await,
                )
            })
            .await
    }

    pub async fn other_team_allocations(
        &self,
        field: &str,
        owner_id: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    side,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::other_team_allocations(db, field, owner_id).await,
                )
            })
            .await
    }
    pub async fn update_team_settings(
        &self,
        team_id: &str,
        changes: &serde_json::value::RawValue,
        guard_budget: bool,
        expected_budget: Option<f64>,
        expected_organization: Option<&str>,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| {
                        queries::update_team_settings(
                            db,
                            team_id,
                            changes,
                            guard_budget,
                            expected_budget,
                            expected_organization,
                        )
                        .await
                    },
                )
            })
            .await
    }

    pub async fn lock_team_window_settings(
        &self,
        row_id: &str,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "query_raw",
            table: None,
            operation: None,
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::SearchPath,
                    async |db| queries::lock_team_window_settings(db, row_id).await,
                )
            })
            .await
    }
    pub async fn update_team(
        &self,
        team_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::update_team(db, team_id, changes).await,
                )
            })
            .await
    }
    pub async fn create_team_record(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::create_team_record(db, values).await,
                )
            })
            .await
    }

    pub async fn remove_member(
        &self,
        team_id: &str,
        user_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_TeamTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::remove_member(db, team_id, user_id).await,
                )
            })
            .await
    }
}

/// The steps of a team insert, in the order `new_team` makes them.
pub(super) async fn insert_once(
    connections: &mut impl Connections,
    team: &NewTeam,
) -> Result<InsertedTeam, litellm_db::Error> {
    let created = connections
        .with(Side::Writer, async |db| {
            queries::insert_team(db, team).await
        })
        .await?;
    if created.is_none() {
        let stored = connections
            .with(Side::Writer, async |db| {
                queries::find_team(db, &team.team_id).await
            })
            .await?;
        return Ok(InsertedTeam {
            team: Inserted::Conflict(stored),
            access_groups: Vec::new(),
        });
    }
    let access_groups = reconcile_access_groups(connections, &team.team_id).await?;
    let stored = connections
        .with(Side::Writer, async |db| {
            queries::find_team(db, &team.team_id).await
        })
        .await?
        .ok_or(sqlx::Error::RowNotFound)?;
    Ok(InsertedTeam {
        team: Inserted::Created(stored),
        access_groups,
    })
}

/// Mirrors the team's `access_group_ids` into each access group's `assigned_team_ids`, and returns every group on
/// either side of it.
async fn reconcile_access_groups(
    connections: &mut impl Connections,
    team_id: &str,
) -> Result<Vec<String>, litellm_db::Error> {
    connections
        .with(Side::Writer, async |db| {
            queries::lock_team(db, team_id).await
        })
        .await?;
    let wanted = connections
        .with(Side::Writer, async |db| {
            queries::lock_team_access_group_ids(db, team_id).await
        })
        .await?
        .unwrap_or_default();
    let affected = connections
        .with(Side::Writer, async |db| {
            queries::access_groups_of_team(db, team_id, &wanted).await
        })
        .await?;
    let additions: Vec<String> = affected
        .iter()
        .filter(|group| !group.attached)
        .map(|group| group.access_group_id.clone())
        .collect();
    let removals: Vec<String> = affected
        .iter()
        .filter(|group| !wanted.contains(&group.access_group_id))
        .map(|group| group.access_group_id.clone())
        .collect();
    let changed: Vec<String> = additions.iter().chain(&removals).cloned().collect();
    if !changed.is_empty() {
        connections
            .with(Side::Writer, async |db| {
                queries::lock_access_groups(db, &changed).await
            })
            .await?;
    }
    if !additions.is_empty() {
        connections
            .with(Side::Writer, async |db| {
                queries::attach_team_to_access_groups(db, team_id, &additions).await
            })
            .await?;
    }
    if !removals.is_empty() {
        connections
            .with(Side::Writer, async |db| {
                queries::detach_team_from_access_groups(db, team_id, &removals).await
            })
            .await?;
    }
    Ok(affected
        .into_iter()
        .map(|group| group.access_group_id)
        .collect())
}

#[derive(Clone, Copy)]
pub struct RosterPageParams<'a> {
    pub team_id: &'a str,
    pub filters: &'a serde_json::value::RawValue,
    pub ordering: &'a [String],
    pub take: i64,
    pub skip: i64,
}
