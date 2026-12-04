//! Reading spend for the management API (design §8.11 `spend`, `spend/events`; plan P10 Task 24):
//! the daily and monthly rollups and the events of one request. Reads go through the analytics
//! pool, which is the read replica when one is configured (D20).

use std::future::Future;

use litellm_domain::ids::{
    AgentId, ApiKeyId, MembershipId, OrgId, ProjectId, RequestId, TeamId, UserId,
};
use litellm_domain::money::Money;

use crate::tenancy::TenancyError;

/// The rollup period a query reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Granularity {
    Day,
    Month,
}

impl Granularity {
    pub fn as_str(self) -> &'static str {
        match self {
            Granularity::Day => "day",
            Granularity::Month => "month",
        }
    }
}

/// What the rows of a query are summed over: every provider of one resource, or every resource
/// of one provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollupGroup {
    Resource,
    Provider,
}

/// The sort key of the last row of a page: `(scope_id, period_start, a, b)` where `(a, b)` is
/// `(resource_kind, resource_id)` for [`RollupGroup::Resource`] and `(provider, "")` for
/// [`RollupGroup::Provider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpendKey {
    pub scope_id: String,
    pub period_start: String,
    pub a: String,
    pub b: String,
}

/// One page request over `spend_rollups`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpendQuery {
    /// A `spend_rollups.scope_type` value other than `org_team`.
    pub scope_type: &'static str,
    /// The scope ids the caller may read (ULID text); never empty.
    pub scope_ids: Vec<String>,
    /// `YYYY-MM-DD`, inclusive.
    pub from: String,
    /// `YYYY-MM-DD`, exclusive.
    pub to: String,
    pub granularity: Granularity,
    pub group: RollupGroup,
    pub after: Option<SpendKey>,
    pub limit: u32,
}

/// One page request over the rollups of the calls one agent served (design §8.23.7: the rows with
/// `resource_kind = agent`). Each operation has exactly one `org_team` row, so summing them counts
/// every call once whatever organization made it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSpendQuery {
    pub agent: AgentId,
    /// `YYYY-MM-DD`, inclusive.
    pub from: String,
    /// `YYYY-MM-DD`, exclusive.
    pub to: String,
    pub granularity: Granularity,
    /// Only `period_start` of the key orders the rows of one agent.
    pub after: Option<SpendKey>,
    pub limit: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpendRow {
    pub scope_id: String,
    pub period_start: String,
    pub resource_kind: Option<String>,
    pub resource_id: Option<String>,
    pub provider: Option<String>,
    pub cost: Money,
    pub metered_only_cost: Money,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub requests: i64,
}

impl SpendRow {
    /// The position of this row in its query's order.
    pub fn key(&self, group: RollupGroup) -> SpendKey {
        let (a, b) = match group {
            RollupGroup::Resource => (
                self.resource_kind.clone().unwrap_or_default(),
                self.resource_id.clone().unwrap_or_default(),
            ),
            RollupGroup::Provider => (self.provider.clone().unwrap_or_default(), String::new()),
        };
        SpendKey {
            scope_id: self.scope_id.clone(),
            period_start: self.period_start.clone(),
            a,
            b,
        }
    }
}

/// One `spend_events` row with the ancestry its authorization needs.
#[derive(Debug, Clone, PartialEq)]
pub struct SpendEventRow {
    pub event_id: String,
    pub event_at: String,
    pub operation_id: String,
    pub request_id: String,
    pub attempt_index: i32,
    pub role: String,
    pub origin: String,
    pub kind: String,
    pub status: String,
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
    pub resource_kind: String,
    pub resource_id: String,
    pub provider: Option<String>,
    pub cost: Money,
    pub price_missing: bool,
    pub tags: Vec<String>,
}

/// A membership of a user and where it sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MembershipRef {
    pub id: MembershipId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub project: Option<ProjectId>,
}

pub trait SpendReadRepo: Send + Sync {
    /// One page of rollup rows in key order, at most `query.limit` of them.
    fn rollups(
        &self,
        query: &SpendQuery,
    ) -> impl Future<Output = Result<Vec<SpendRow>, TenancyError>> + Send;

    /// The owner of an agent: `None` when there is no such agent (a deleted one still has its
    /// owner), `Some(None)` for a gateway-wide one.
    fn agent_owner(
        &self,
        agent: AgentId,
    ) -> impl Future<Output = Result<Option<Option<OrgId>>, TenancyError>> + Send;

    /// One page of the rollup rows of an agent in period order, at most `query.limit` of them.
    fn agent_rollups(
        &self,
        query: &AgentSpendQuery,
    ) -> impl Future<Output = Result<Vec<SpendRow>, TenancyError>> + Send;

    /// The events of one request, oldest first.
    fn events_by_request(
        &self,
        request: RequestId,
    ) -> impl Future<Output = Result<Vec<SpendEventRow>, TenancyError>> + Send;

    /// The memberships of a user.
    fn memberships_of_user(
        &self,
        user: UserId,
    ) -> impl Future<Output = Result<Vec<MembershipRef>, TenancyError>> + Send;

    /// The members of a team: each membership and its user.
    fn team_memberships(
        &self,
        team: TeamId,
    ) -> impl Future<Output = Result<Vec<(MembershipId, UserId)>, TenancyError>> + Send;
}
