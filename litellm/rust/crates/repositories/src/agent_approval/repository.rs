//! The agent approval repository: the questions a person is asked before a risky service call, and their answers.
//!
//! A row covers one exact request, known only by its hash, for one person, team, and agent. Times are the
//! database's clock, so every worker agrees on when an answer is too old.

use std::time::Duration;

use litellm_db::Call;

use super::queries::{self, AgentApproval, ApprovalClaim};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const CLAIM: Call = Call {
    call_type: "claim_agent_approval",
    table: Some("LiteLLM_AgentApproval"),
    operation: Some("update"),
};

const FIND: Call = Call {
    call_type: "find_agent_approval",
    table: Some("LiteLLM_AgentApproval"),
    operation: Some("find_unique"),
};

const DECIDE: Call = Call {
    call_type: "decide_agent_approval",
    table: Some("LiteLLM_AgentApproval"),
    operation: Some("update"),
};

/// The request someone has to agree to, and everyone it is for.
#[derive(Clone, Copy, Debug)]
pub struct ApprovalRequest<'a> {
    pub agent_id: &'a str,
    pub team_id: &'a str,
    pub user_id: &'a str,
    pub service_id: &'a str,
    pub request_hash: &'a str,
}

/// An answer. `lasts` is how long a first answer holds, and answering again never prolongs it.
#[derive(Clone, Copy, Debug)]
pub struct ApprovalDecision<'a> {
    pub status: &'a str,
    pub decided_by: &'a str,
    pub lasts: Duration,
}

/// Reads and writes `LiteLLM_AgentApproval`.
pub struct AgentApprovalRepository {
    database: Database,
}

impl AgentApprovalRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Spends an approval on this request, or says what it still waits for. The question is stored as `new_id`
    /// when nobody was asked yet, and stays open for `waits`.
    pub async fn claim(
        &self,
        request: ApprovalRequest<'_>,
        new_id: &str,
        waits: Duration,
    ) -> Result<ApprovalClaim, litellm_db::Error> {
        self.database
            .run(CLAIM, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::claim_approval(db, request, new_id, waits).await
                    })
            })
            .await
    }

    pub async fn find(
        &self,
        approval_id: &str,
        agent_id: &str,
    ) -> Result<Option<AgentApproval>, litellm_db::Error> {
        self.database
            .run(FIND, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_approval(db, approval_id, agent_id).await
                    })
            })
            .await
    }

    /// `None` when it is expired, already used, or was turned down and this is a yes.
    pub async fn decide(
        &self,
        approval_id: &str,
        agent_id: &str,
        decision: ApprovalDecision<'_>,
    ) -> Result<Option<AgentApproval>, litellm_db::Error> {
        self.database
            .run(DECIDE, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::decide_approval(db, approval_id, agent_id, decision).await
                    })
            })
            .await
    }
}
