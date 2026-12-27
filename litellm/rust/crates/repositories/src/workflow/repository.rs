use litellm_db::{Call, Error};
use serde_json::value::RawValue;

use super::queries::{self, WorkflowEvent, WorkflowMessage, WorkflowRun};
use crate::database::DefaultSchema;
use crate::{Database, Side};

pub struct WorkflowRepository {
    database: Database,
}

impl WorkflowRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    async fn next_event(&self, run_id: &str) -> Result<i64, Error> {
        const READ: Call = Call {
            call_type: "find_many",
            table: Some("LiteLLM_WorkflowEvent"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::next_event(db, run_id).await
                    })
            })
            .await
    }

    async fn next_message(&self, run_id: &str) -> Result<i64, Error> {
        const READ: Call = Call {
            call_type: "find_many",
            table: Some("LiteLLM_WorkflowMessage"),
            operation: Some("find_many"),
        };
        self.database
            .run(READ, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::next_message(db, run_id).await
                    })
            })
            .await
    }

    pub async fn create(
        &self,
        workflow_type: &str,
        created_by: &str,
        input_json: Option<&RawValue>,
        metadata: Option<&RawValue>,
    ) -> Result<WorkflowRun, Error> {
        const CALL: Call = Call {
            call_type: "create",
            table: Some("LiteLLM_WorkflowRun"),
            operation: Some("create"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::create(db, workflow_type, created_by, input_json, metadata).await
                    })
            })
            .await
    }

    pub async fn find(&self, run_id: &str, latest: bool) -> Result<Option<WorkflowRun>, Error> {
        const CALL: Call = Call {
            call_type: "find_unique",
            table: Some("LiteLLM_WorkflowRun"),
            operation: Some("find_unique"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::find(db, run_id, latest).await
                    })
            })
            .await
    }

    pub async fn runs(
        &self,
        workflow_type: Option<&str>,
        statuses: Option<&[String]>,
        owner: Option<&str>,
        limit: i64,
    ) -> Result<Vec<WorkflowRun>, Error> {
        const CALL: Call = Call {
            call_type: "find_many",
            table: Some("LiteLLM_WorkflowRun"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::runs(db, workflow_type, statuses, owner, limit).await
                    })
            })
            .await
    }

    pub async fn update(
        &self,
        run_id: &str,
        status: Option<&str>,
        output: Option<&RawValue>,
        metadata: Option<&RawValue>,
    ) -> Result<Option<WorkflowRun>, Error> {
        const CALL: Call = Call {
            call_type: "update",
            table: Some("LiteLLM_WorkflowRun"),
            operation: Some("update"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::update(db, run_id, status, output, metadata).await
                    })
            })
            .await
    }

    pub async fn append_event(
        &self,
        run_id: &str,
        event_type: &str,
        step_name: &str,
        data: Option<&RawValue>,
        status: Option<&str>,
    ) -> Result<Option<WorkflowEvent>, Error> {
        const CALL: Call = Call {
            call_type: "create",
            table: Some("LiteLLM_WorkflowEvent"),
            operation: Some("create"),
        };
        let sequence_number = self.next_event(run_id).await?;
        self.database
            .run(CALL, || {
                self.database.transaction(async |tx| {
                    let event = queries::append_event(
                        tx.executor(),
                        run_id,
                        event_type,
                        step_name,
                        data,
                        sequence_number,
                    )
                    .await?;
                    if let (Some(_), Some(status)) = (&event, status) {
                        queries::set_status(tx.executor(), run_id, status).await?;
                    }
                    Ok(event)
                })
            })
            .await
    }

    pub async fn append_message(
        &self,
        run_id: &str,
        role: &str,
        content: &str,
        session_id: Option<&str>,
    ) -> Result<Option<WorkflowMessage>, Error> {
        const CALL: Call = Call {
            call_type: "create",
            table: Some("LiteLLM_WorkflowMessage"),
            operation: Some("create"),
        };
        let sequence_number = self.next_message(run_id).await?;
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::append_message(
                            db,
                            run_id,
                            role,
                            content,
                            session_id,
                            sequence_number,
                        )
                        .await
                    })
            })
            .await
    }

    pub async fn events(&self, run_id: &str, limit: i64) -> Result<Vec<WorkflowEvent>, Error> {
        const CALL: Call = Call {
            call_type: "find_many",
            table: Some("LiteLLM_WorkflowEvent"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::events(db, run_id, limit).await
                    })
            })
            .await
    }

    pub async fn messages(&self, run_id: &str, limit: i64) -> Result<Vec<WorkflowMessage>, Error> {
        const CALL: Call = Call {
            call_type: "find_many",
            table: Some("LiteLLM_WorkflowMessage"),
            operation: Some("find_many"),
        };
        self.database
            .run(CALL, || {
                self.database
                    .query(Side::Read, DefaultSchema::Public, async |db| {
                        queries::messages(db, run_id, limit).await
                    })
            })
            .await
    }
}
