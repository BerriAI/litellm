//! The proxy model repository: every model deployment stored in `LiteLLM_ProxyModelTable`.

use litellm_db::Call;
use serde_json::value::RawValue;

use super::queries::{self, ProxyModel};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const FIND_PROXY_MODELS: Call = Call {
    call_type: "find_many",
    table: Some("LiteLLM_ProxyModelTable"),
    operation: Some("find_many"),
};

const CREATE_PROXY_MODEL: Call = Call {
    call_type: "create",
    table: Some("LiteLLM_ProxyModelTable"),
    operation: Some("insert"),
};

const UPDATE_PROXY_MODEL: Call = Call {
    call_type: "update",
    table: Some("LiteLLM_ProxyModelTable"),
    operation: Some("update"),
};

/// A deployment to store. The host encrypts `litellm_params` first, but the type still has no `Debug`.
#[derive(Clone)]
pub struct NewProxyModel {
    pub model_id: String,
    pub model_name: String,
    pub litellm_params: Box<RawValue>,
    pub model_info: Box<RawValue>,
    pub blocked: bool,
    pub written_by: String,
}

/// Reads and writes `LiteLLM_ProxyModelTable`.
pub struct ProxyModelRepository {
    database: Database,
}

impl ProxyModelRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Every stored deployment, in no particular order. `prefer_writer` reads the writer, so a model another pod
    /// just added is never missing and one it just deleted never lingers, unless the writer is down, when the
    /// replica keeps a boot during a writer outage loading models, like Python's `get_models_from_db`.
    pub async fn find_all(
        &self,
        prefer_writer: bool,
    ) -> Result<Vec<ProxyModel>, litellm_db::Error> {
        self.database
            .run(FIND_PROXY_MODELS, || async {
                let mut session = if prefer_writer {
                    self.database.writer_preferred_session().await?
                } else {
                    self.database.open_session(Side::Read).await?
                };
                session
                    .query(DefaultSchema::Public, async |db| {
                        queries::find_proxy_models(db).await
                    })
                    .await
            })
            .await
    }

    /// Stores `model` and answers its row, or `None` when its id is taken.
    pub async fn insert(
        &self,
        model: &NewProxyModel,
    ) -> Result<Option<ProxyModel>, litellm_db::Error> {
        self.database
            .run(CREATE_PROXY_MODEL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::insert_proxy_model(db, model).await
                    })
            })
            .await
    }

    /// Blocks or unblocks the deployment and answers its row, or `None` when no row has that id.
    pub async fn set_blocked(
        &self,
        model_id: &str,
        blocked: bool,
        written_by: &str,
    ) -> Result<Option<ProxyModel>, litellm_db::Error> {
        self.database
            .run(UPDATE_PROXY_MODEL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::set_proxy_model_blocked(db, model_id, blocked, written_by).await
                    })
            })
            .await
    }

    /// Replaces the deployment's `model_info`. Whether a row had that id.
    pub async fn set_model_info(
        &self,
        model_id: &str,
        model_info: &RawValue,
    ) -> Result<bool, litellm_db::Error> {
        self.database
            .run(UPDATE_PROXY_MODEL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::set_proxy_model_info(db, model_id, model_info).await
                    })
            })
            .await
    }

    pub async fn record_by_model_id(
        &self,
        model_id: &str,
        side: crate::Side,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_unique",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_unique"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::record_by_model_id(db, model_id).await
                    })
            })
            .await
    }

    pub async fn records_by_model_name_in(
        &self,
        model_name_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_model_name_in(db, model_name_in).await
                    })
            })
            .await
    }

    pub async fn records_by_model_id_in(
        &self,
        model_id_in: &[String],
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_model_id_in(db, model_id_in).await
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
            table: Some("LiteLLM_ProxyModelTable"),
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

    pub async fn records_by_model_id_not(
        &self,
        model_id_not: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_model_id_not(db, model_id_not).await
                    })
            })
            .await
    }

    pub async fn records_by_model_name(
        &self,
        model_name: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const READ: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::records_by_model_name(db, model_name).await
                    })
            })
            .await
    }

    pub async fn delete_by_model_id(
        &self,
        model_id: &str,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const WRITE: litellm_db::Call = litellm_db::Call {
            call_type: "delete",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("delete"),
        };
        self.database
            .run(WRITE, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_by_model_id(db, model_id).await,
                )
            })
            .await
    }
    pub async fn backing_deployments(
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
                    async |db| queries::backing_deployments(db, model_name).await,
                )
            })
            .await
    }

    pub async fn extend_model_allowlists(
        &self,
        previous: &str,
        replacement: &str,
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
                    async |db| queries::extend_model_allowlists(db, previous, replacement).await,
                )
            })
            .await
    }

    pub async fn replace_model_allowlists(
        &self,
        previous: &str,
        replacement: &str,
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
                    async |db| queries::replace_model_allowlists(db, previous, replacement).await,
                )
            })
            .await
    }
    pub async fn change_parameters(
        &self,
        model_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_parameters(db, model_id, changes).await,
                )
            })
            .await
    }

    pub async fn lock_tag_models(
        &self,
        model_ids: &[String],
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
                    async |db| queries::lock_tag_models(db, model_ids).await,
                )
            })
            .await
    }

    pub async fn try_lock_access_group(
        &self,
        access_group: &str,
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
                    async |db| queries::try_lock_access_group(db, access_group).await,
                )
            })
            .await
    }

    pub async fn try_lock_access_group_models(
        &self,
        model_ids: &[String],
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
                    async |db| queries::try_lock_access_group_models(db, model_ids).await,
                )
            })
            .await
    }

    pub async fn apply_access_group_changes(
        &self,
        changes: &serde_json::value::RawValue,
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::apply_access_group_changes(db, changes).await,
                )
            })
            .await
    }
    pub async fn insert_deployment(
        &self,
        values: &serde_json::value::RawValue,
    ) -> Result<crate::RawJson, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "create",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::insert_deployment(db, values).await,
                )
            })
            .await
    }

    pub async fn change_deployment(
        &self,
        model_id: &str,
        changes: &serde_json::value::RawValue,
    ) -> Result<Option<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "update",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::change_deployment(db, model_id, changes).await,
                )
            })
            .await
    }
    pub async fn lock_capability(
        &self,
        key: i64,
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
                    async |db| queries::lock_capability(db, key).await,
                )
            })
            .await
    }

    pub async fn lock_model(
        &self,
        model_id: &str,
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
                    async |db| queries::lock_model(db, model_id).await,
                )
            })
            .await
    }

    pub async fn routers_claiming_capability(
        &self,
        input: RoutersClaimingCapabilityParams<'_>,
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
                    async |db| queries::routers_claiming_capability(db, input).await,
                )
            })
            .await
    }

    pub async fn team_deployments(
        &self,
        prefix: &str,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::team_deployments(db, prefix).await
                    })
            })
            .await
    }

    pub async fn strategy_router_identities(
        &self,
        model_name: Option<&str>,
        model_id: &str,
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
                    async |db| queries::strategy_router_identities(db, model_name, model_id).await,
                )
            })
            .await
    }

    pub async fn delete_team_deployments(
        &self,
        model_ids: &[String],
    ) -> Result<u64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "delete_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("delete_many"),
        };
        self.database
            .run(CALL, || {
                self.database.query(
                    crate::Side::Writer,
                    crate::database::DefaultSchema::Public,
                    async |db| queries::delete_team_deployments(db, model_ids).await,
                )
            })
            .await
    }
    pub async fn count_searched_models(
        &self,
        search: &str,
        model_name: Option<&str>,
        blocked: Option<bool>,
        router_ids: &[String],
        side: crate::Side,
    ) -> Result<i64, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "count",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("count"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::count_searched_models(db, search, model_name, blocked, router_ids)
                            .await
                    })
            })
            .await
    }

    pub async fn searched_models(
        &self,
        input: SearchedModelsParams<'_>,
        side: crate::Side,
    ) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
        const CALL: litellm_db::Call = litellm_db::Call {
            call_type: "find_many",
            table: Some("LiteLLM_ProxyModelTable"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(side, crate::database::DefaultSchema::Public, async |db| {
                        queries::searched_models(db, input).await
                    })
            })
            .await
    }
}

#[derive(Clone, Copy)]
pub struct RoutersClaimingCapabilityParams<'a> {
    pub except_id: &'a str,
    pub capability: &'a str,
    pub built_in_tiers: &'a [String],
    pub llm_types: &'a [String],
    pub operator_fields: &'a [String],
    pub default_instructions: &'a str,
}

#[derive(Clone, Copy)]
pub struct SearchedModelsParams<'a> {
    pub search: &'a str,
    pub model_name: Option<&'a str>,
    pub blocked: Option<bool>,
    pub router_ids: &'a [String],
    pub take: i64,
}
