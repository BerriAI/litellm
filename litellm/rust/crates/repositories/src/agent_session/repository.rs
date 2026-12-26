//! The agent session repository: starts, reads, renews and ends the sessions an agent platform opens for its runs,
//! and lists what a session called.
//!
//! A session's token is a virtual key, so renewing or ending a session changes its row and its key in one
//! statement. A row that has ended is never opened again. Every time is the database's clock, so workers and
//! hosts with different clocks agree on when a session is over.

use std::time::Duration;

use litellm_db::Call;
use serde_json::value::RawValue;

use super::queries::{self, AgentSession, AgentSessionLog, SessionPeriod, SessionStanding};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const CREATE_SESSION: Call = Call {
    call_type: "create_agent_session",
    table: Some("LiteLLM_AgentSession"),
    operation: Some("insert"),
};

const FIND_SESSION: Call = Call {
    call_type: "find_agent_session",
    table: Some("LiteLLM_AgentSession"),
    operation: Some("find_unique"),
};

const RENEW_SESSION: Call = Call {
    call_type: "renew_agent_session",
    table: Some("LiteLLM_AgentSession"),
    operation: Some("update"),
};

const END_SESSION: Call = Call {
    call_type: "end_agent_session",
    table: Some("LiteLLM_AgentSession"),
    operation: Some("update"),
};

const END_EXPIRED_SESSIONS: Call = Call {
    call_type: "end_expired_agent_sessions",
    table: Some("LiteLLM_AgentSession"),
    operation: Some("update"),
};

const SESSION_LOGS: Call = Call {
    call_type: "find_agent_session_logs",
    table: Some("LiteLLM_SpendLogs"),
    operation: Some("find_many"),
};

const SESSION_STANDING: Call = Call {
    call_type: "find_agent_session_standing",
    table: Some("LiteLLM_AgentSession"),
    operation: Some("find_unique"),
};

const FIND_PERSON: Call = Call {
    call_type: "find_agent_session_person",
    table: Some("LiteLLM_UserTable"),
    operation: Some("find_many"),
};

/// Who a session acts for.
#[derive(Clone, Copy, Debug)]
pub struct SessionParties<'a> {
    pub agent_id: &'a str,
    pub team_id: &'a str,
    pub user_id: Option<&'a str>,
}

/// How a platform names the person a session is for.
#[derive(Clone, Debug)]
pub enum PersonRef {
    UserId(String),
    SsoUserId(String),
    Email(String),
}

/// A session to start. `lifetime` is its first period and `max_lifetime` bounds every renewal after it.
pub struct NewAgentSession<'a> {
    pub id: &'a str,
    pub key_hash: &'a str,
    pub agent_id: &'a str,
    pub team_id: &'a str,
    pub user_id: Option<&'a str>,
    pub models: &'a [String],
    pub mcp_servers: &'a [String],
    pub services: &'a [String],
    pub metadata: &'a RawValue,
    pub lifetime: Duration,
    pub max_lifetime: Duration,
}

/// Reads and writes `LiteLLM_AgentSession`, and the `LiteLLM_VerificationToken` row each session owns.
pub struct AgentSessionRepository {
    database: Database,
}

impl AgentSessionRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Stores the session and returns its first period. Its key is created after it, by the host.
    pub async fn insert(
        &self,
        session: &NewAgentSession<'_>,
    ) -> Result<SessionPeriod, litellm_db::Error> {
        self.database
            .run(CREATE_SESSION, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::insert_session(db, session).await
                    })
            })
            .await
    }

    pub async fn find(&self, id: &str) -> Result<Option<AgentSession>, litellm_db::Error> {
        self.database
            .run(FIND_SESSION, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_session(db, id).await
                    })
            })
            .await
    }

    /// Runs a live session and its key for `lifetime` from now, or to its last possible moment if that is sooner.
    /// `None` when the session has ended or expired, or its key is gone.
    pub async fn renew(
        &self,
        id: &str,
        lifetime: Duration,
    ) -> Result<Option<SessionPeriod>, litellm_db::Error> {
        self.database
            .run(RENEW_SESSION, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::renew_session(db, id, lifetime).await
                    })
            })
            .await
    }

    /// Ends the session and deletes its key. Ending it again keeps the first end time and reason, and still
    /// deletes a key that is left.
    pub async fn end(&self, id: &str, reason: &str) -> Result<(), litellm_db::Error> {
        self.database
            .run(END_SESSION, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::end_session(db, id, reason).await
                    })
            })
            .await
    }

    /// Ends up to `limit` of the agent's sessions whose period ran out, and deletes their keys.
    pub async fn end_expired(&self, agent_id: &str, limit: i64) -> Result<(), litellm_db::Error> {
        self.database
            .run(END_EXPIRED_SESSIONS, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::end_expired_sessions(db, agent_id, limit).await
                    })
            })
            .await
    }

    /// Whether the parties may still act and `session_id` is still live, read from the writer so a revocation holds
    /// on every host from its commit on. `services` limits the stored services that come with it to those names.
    pub async fn find_standing(
        &self,
        parties: SessionParties<'_>,
        session_id: Option<&str>,
        services: Option<&[String]>,
    ) -> Result<SessionStanding, litellm_db::Error> {
        self.database
            .run(SESSION_STANDING, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_session_standing(db, parties, session_id, services).await
                    })
            })
            .await
    }

    /// Up to two users `person` names, so the caller can refuse an email two users share.
    pub async fn find_up_to_two_people(
        &self,
        person: &PersonRef,
    ) -> Result<Vec<String>, litellm_db::Error> {
        self.database
            .run(FIND_PERSON, || {
                self.database
                    .query(Side::Writer, DefaultSchema::Public, async |db| {
                        queries::find_person_ids(db, person).await
                    })
            })
            .await
    }

    /// The newest `limit` calls made with the session's key.
    pub async fn find_logs(
        &self,
        key_hash: &str,
        limit: i64,
    ) -> Result<Vec<AgentSessionLog>, litellm_db::Error> {
        self.database
            .run(SESSION_LOGS, || {
                self.database
                    .query(Side::Read, DefaultSchema::SearchPath, async |db| {
                        queries::find_session_logs(db, key_hash, limit).await
                    })
            })
            .await
    }
}
