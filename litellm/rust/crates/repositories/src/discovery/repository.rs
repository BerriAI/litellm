use super::{
    DiscoveryCompletion, DiscoveryEdit, DiscoveryPage, DiscoveryState, NewDiscoverySource,
    ObservedAgent,
};
use chrono::{DateTime, Utc};
use litellm_db::Error;
use serde_json::value::RawValue;
use uuid::Uuid;

use super::queries;
use crate::{Database, RawJson, Side, database::DefaultSchema};
use litellm_db::Call;

pub struct DiscoveryRepository {
    database: Database,
}

impl DiscoveryRepository {
    pub fn new(database: Database) -> Result<Self, Error> {
        database.require_discovery()?;
        Ok(Self { database })
    }

    pub async fn load(&self, key: &str, read: bool, setup: bool) -> Result<DiscoveryState, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_load",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .transaction_in(DefaultSchema::SearchPath, async |db| {
                            queries::load(db, key, read, setup).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn inventory(
        &self,
        ids: &[Uuid],
        missing: bool,
        after_source: Option<Uuid>,
        after_agent: Option<&str>,
    ) -> Result<DiscoveryPage, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_inventory",
                    table: Some("LiteLLM_ResourceDiscoveryInventory"),
                    operation: None,
                },
                || async {
                    self.database
                        .transaction_in(DefaultSchema::SearchPath, async |db| {
                            queries::inventory(db, ids, missing, after_source, after_agent).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn observe(&self, agents: &[ObservedAgent]) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_observe",
                    table: Some("LiteLLM_ResourceDiscoveryInventory"),
                    operation: None,
                },
                || async {
                    self.database
                        .transaction_in(DefaultSchema::SearchPath, async |db| {
                            queries::observe(db, agents).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn publish(&self, now: DateTime<Utc>, source_id: Uuid) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_publish",
                    table: Some("LiteLLM_ResourceDiscoveryInventory"),
                    operation: None,
                },
                || async {
                    self.database
                        .transaction_in(DefaultSchema::SearchPath, async |db| {
                            queries::publish(db, now, source_id).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn held(&self) -> Result<Option<RawJson>, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_held",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::held(db).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn end_scan(&self, completion: &DiscoveryCompletion) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_end_scan",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::end_scan(db, completion).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn claim(
        &self,
        scan_id: Uuid,
        expires: DateTime<Utc>,
        attempted: DateTime<Utc>,
        source_id: Uuid,
    ) -> Result<Option<RawJson>, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_claim",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::claim(db, scan_id, expires, attempted, source_id).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn renew(&self, seconds: f64, source_id: Uuid) -> Result<bool, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_renew",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::renew(db, seconds, source_id).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn live(&self, source_id: Uuid) -> Result<bool, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_live",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::live(db, source_id).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn back_off(&self, until: DateTime<Utc>, source_id: Uuid) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_back_off",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::back_off(db, until, source_id).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn purge(&self, cutoff: DateTime<Utc>) -> Result<bool, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_purge",
                    table: Some("LiteLLM_ResourceDiscoveryInventory"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::purge(db, cutoff).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn create(&self, source: &NewDiscoverySource) -> Result<Option<RawJson>, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_create",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::create(db, source).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn edit(&self, edit: &DiscoveryEdit) -> Result<Option<RawJson>, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_edit",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::edit(db, edit).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn set_switch(&self, setting: &RawValue, key: &str) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_set_switch",
                    table: Some("LiteLLM_Config"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::set_switch(db, setting, key).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn schedule(&self, due: DateTime<Utc>, source_id: Uuid) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_schedule",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::schedule(db, due, source_id).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn schedule_all(&self, now: DateTime<Utc>) -> Result<(), Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_schedule_all",
                    table: Some("LiteLLM_ResourceDiscoverySource"),
                    operation: None,
                },
                || async {
                    self.database
                        .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::schedule_all(db, now).await
                        })
                        .await
                },
            )
            .await
    }

    pub async fn registrations(&self) -> Result<Vec<RawJson>, Error> {
        self.database
            .run(
                Call {
                    call_type: "discovery_registrations",
                    table: Some("LiteLLM_AgentsTable"),
                    operation: None,
                },
                || async {
                    self.database
                        .recoverable_query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                            queries::registrations(db).await
                        })
                        .await
                },
            )
            .await
    }
}
