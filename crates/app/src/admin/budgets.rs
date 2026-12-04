//! Budget balances and adjustments (design §8.11.3, §8.11.8; plan P10 Task 13): the one way to
//! credit a budget. The ledger stays immutable: an adjustment raises the account's available
//! amount and nothing else. Authorization uses the target read from the owner's rows, and the
//! request's idempotency claim is taken in the ledger's own transaction.

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Caller, Decision, KeyScope, Target, authorize};
use litellm_domain::ids::{ApiKeyId, EndUserId, MembershipId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::limits::account::AccountKey;
use litellm_domain::limits::{BudgetPeriod, LimitScope, ScopeKind, period_start};
use litellm_domain::money::Money;
pub use litellm_ports::billing::AdjustOutcome;
use litellm_ports::billing::{BillingError, BillingRepo};
use litellm_ports::budgets::{BalanceReach, BalanceRow, BudgetReadRepo};
use litellm_ports::clock::Clock;
use litellm_ports::idempotency::{IdempotencyKey, principal_id};
use litellm_ports::tenancy::{Actor, LimitTarget, TenancyRepo};
use serde_json::Value;

use super::failure::{AdminFailure, FieldError};
use super::idempotent::request_digest;
use super::scope::TargetLoader;

const REASON_MAX_CHARS: usize = 1000;

/// A budget adjustment as requested.
#[derive(Debug, Clone, PartialEq)]
pub struct AdjustRequest {
    pub scope_type: String,
    pub scope_id: String,
    pub period: BudgetPeriod,
    pub amount: Money,
    pub reason: String,
}

pub struct BudgetAdmin<B, V, R, C> {
    billing: B,
    reads: V,
    loader: TargetLoader<R>,
    clock: C,
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

/// The entity whose rows say who owns the account; `None` for scopes without an owning row
/// (tags, model groups, ...), which only a platform-wide caller reaches.
fn owner_of(kind: ScopeKind, id: &str) -> Result<Option<LimitTarget>, AdminFailure> {
    let bad = || AdminFailure::NotFound;
    Ok(match kind {
        ScopeKind::Org => Some(LimitTarget::Org(id.parse::<OrgId>().map_err(|_| bad())?)),
        ScopeKind::Team => Some(LimitTarget::Team(id.parse::<TeamId>().map_err(|_| bad())?)),
        ScopeKind::Project => Some(LimitTarget::Project(
            id.parse::<ProjectId>().map_err(|_| bad())?,
        )),
        ScopeKind::Key => Some(LimitTarget::Key(id.parse::<ApiKeyId>().map_err(|_| bad())?)),
        ScopeKind::Membership => Some(LimitTarget::Membership(
            id.parse::<MembershipId>().map_err(|_| bad())?,
        )),
        ScopeKind::EndUser => Some(LimitTarget::EndUser(
            id.parse::<EndUserId>().map_err(|_| bad())?,
        )),
        ScopeKind::Tag
        | ScopeKind::ModelGroup
        | ScopeKind::AgentSession
        | ScopeKind::McpServer
        | ScopeKind::ShadowEvalJob
        | ScopeKind::EnqueuedTokens => None,
    })
}

/// Where a session may read its own budgets: the self-read of `spend:read` through
/// [`visible_scope`], nothing when no grant allows it.
fn self_read_reach(actor: &Actor) -> Result<BalanceReach, AdminFailure> {
    let reach = match visible_scope(&actor.subject, AdminResource::Spend) {
        VisibleScope::Platform => BalanceReach {
            all: true,
            ..BalanceReach::default()
        },
        VisibleScope::Orgs(orgs) => BalanceReach {
            orgs: orgs.into_iter().collect(),
            ..BalanceReach::default()
        },
        VisibleScope::Teams(teams) => BalanceReach {
            teams: teams.into_iter().collect(),
            ..BalanceReach::default()
        },
        VisibleScope::Own { teams, .. } => BalanceReach {
            teams: teams.into_iter().collect(),
            ..BalanceReach::default()
        },
        VisibleScope::Scoped {
            orgs, teams, own, ..
        } => BalanceReach {
            all: false,
            orgs: orgs.into_iter().collect(),
            teams: teams
                .into_iter()
                .chain(own.into_iter().flat_map(|(_, teams)| teams))
                .collect(),
        },
        VisibleScope::Projects(_) | VisibleScope::Nothing => return Err(AdminFailure::Forbidden),
    };
    Ok(reach)
}

pub(super) fn acting_user(actor: &Actor) -> Result<UserId, AdminFailure> {
    match actor.subject.caller {
        Caller::Session { user }
        | Caller::Key {
            owner_user: Some(user),
            ..
        }
        | Caller::External {
            user: Some(user), ..
        } => Ok(user),
        _ => Err(AdminFailure::Forbidden),
    }
}

impl<B: BillingRepo, V: BudgetReadRepo, R: TenancyRepo, C: Clock> BudgetAdmin<B, V, R, C> {
    pub fn new(billing: B, reads: V, tenancy: R, clock: C) -> Self {
        Self {
            billing,
            reads,
            loader: TargetLoader::new(tenancy),
            clock,
        }
    }

    /// The target of the owner of `(kind, id)` from its rows, after `permit` accepts the action
    /// there. A row that does not exist or is not visible answers like a forbidden one for
    /// callers without platform-wide reach (D3).
    async fn authorized(
        &self,
        actor: &Actor,
        kind: ScopeKind,
        id: &str,
        action: Action,
    ) -> Result<(), AdminFailure> {
        let target = match owner_of(kind, id)? {
            None => Target::default(),
            Some(owner) => match self.loader.target_of(owner).await {
                Ok(target) => target,
                Err(AdminFailure::NotFound) => {
                    let platform = authorize(&actor.subject, &action, &Target::default());
                    return Err(if platform == Decision::Allow {
                        AdminFailure::NotFound
                    } else {
                        AdminFailure::Forbidden
                    });
                }
                Err(other) => return Err(other),
            },
        };
        match authorize(&actor.subject, &action, &target) {
            Decision::Allow => Ok(()),
            Decision::Deny(_) => Err(AdminFailure::Forbidden),
        }
    }

    /// The current balances of one owner (`spend:read` at the owner).
    /// The caller's own accounts (`scope=me`), after an explicit self-read authorization
    /// (`spend:read`, design §8.11.8 gives `M` the read of its own scopes):
    /// - a console session reads its own membership and key accounts, only in the organizations and
    ///   teams where one of its grants allows it;
    /// - an API key reads its own scope and nothing else, and only with the `admin:read` scope;
    /// - an external principal and the master key are refused: the design gives them no
    ///   budgets of their own.
    pub async fn my_balances(
        &self,
        actor: &Actor,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, AdminFailure> {
        match &actor.subject.caller {
            Caller::Session { user } => {
                let reach = self_read_reach(actor)?;
                self.reads
                    .current_balances_of_user(*user, &reach, resource_kind)
                    .await
                    .map_err(super::scope::failure)
            }
            Caller::Key { key, scopes, .. } => {
                if !scopes.contains(&KeyScope::AdminRead) {
                    return Err(AdminFailure::Forbidden);
                }
                self.reads
                    .current_balances_of_key(*key, resource_kind)
                    .await
                    .map_err(super::scope::failure)
            }
            Caller::External { .. } | Caller::MasterKey => Err(AdminFailure::Forbidden),
        }
    }

    pub async fn balances(
        &self,
        actor: &Actor,
        scope_type: &str,
        scope_id: &str,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, AdminFailure> {
        let kind: ScopeKind = scope_type
            .parse()
            .map_err(|_| invalid("scope_type", "is not a scope type"))?;
        self.authorized(actor, kind, scope_id, Action::Read(AdminResource::Spend))
            .await?;
        self.reads
            .current_balances(kind.as_str(), scope_id, resource_kind)
            .await
            .map_err(super::scope::failure)
    }

    /// Credits the current period's account of `req.scope` (`billing:adjust` at the owner): the
    /// amount is above zero, the reason has 1 to 1000 characters, and the key's claim, the credit
    /// and the audit row commit together. A retry answers [`AdjustOutcome::Replayed`] and credits
    /// nothing.
    pub async fn adjust(
        &self,
        actor: &Actor,
        req: AdjustRequest,
        idem_key: &str,
        request: &Value,
    ) -> Result<AdjustOutcome, AdminFailure> {
        let kind: ScopeKind = req
            .scope_type
            .parse()
            .map_err(|_| invalid("scope_type", "is not a scope type"))?;
        if req.amount.is_negative() || req.amount == Money::ZERO {
            return Err(invalid("amount", "must be greater than zero"));
        }
        let reason_chars = req.reason.chars().count();
        if reason_chars == 0 || reason_chars > REASON_MAX_CHARS {
            return Err(invalid("reason", "must have 1 to 1000 characters"));
        }
        self.authorized(actor, kind, &req.scope_id, Action::AdjustBudget)
            .await?;
        let user = acting_user(actor)?;
        let account = AccountKey {
            scope: LimitScope::owner(kind, req.scope_id.clone()),
            period: req.period,
            period_start: period_start(req.period, self.clock.now()),
        };
        let idem = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: request_digest("budget-adjustment", None, request),
        };
        self.billing
            .adjust_budget(account, req.amount, req.reason, user, Some(&idem))
            .await
            .map_err(|error| match error {
                BillingError::IdempotencyMismatch => AdminFailure::IdempotencyMismatch,
                BillingError::AccountNotFound(_) => AdminFailure::NotFound,
                BillingError::InvalidBatch(reason) => AdminFailure::InvalidRequest {
                    reason: reason.to_owned(),
                },
                other => {
                    tracing::error!(error = %other, "a budget adjustment failed");
                    AdminFailure::Persistence
                }
            })
    }
}

/// What the HTTP layer needs from budgets.
pub trait BudgetFlows: Send + Sync + 'static {
    fn balances(
        &self,
        actor: &Actor,
        scope_type: &str,
        scope_id: &str,
        resource_kind: Option<&str>,
    ) -> impl std::future::Future<Output = Result<Vec<BalanceRow>, AdminFailure>> + Send;

    fn my_balances(
        &self,
        actor: &Actor,
        resource_kind: Option<&str>,
    ) -> impl std::future::Future<Output = Result<Vec<BalanceRow>, AdminFailure>> + Send;

    fn adjust(
        &self,
        actor: &Actor,
        req: AdjustRequest,
        idem_key: &str,
        request: &Value,
    ) -> impl std::future::Future<Output = Result<AdjustOutcome, AdminFailure>> + Send;
}

impl<B, V, R, C> BudgetFlows for BudgetAdmin<B, V, R, C>
where
    B: BillingRepo + 'static,
    V: BudgetReadRepo + 'static,
    R: TenancyRepo + 'static,
    C: Clock + 'static,
{
    async fn balances(
        &self,
        actor: &Actor,
        scope_type: &str,
        scope_id: &str,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, AdminFailure> {
        BudgetAdmin::balances(self, actor, scope_type, scope_id, resource_kind).await
    }

    async fn my_balances(
        &self,
        actor: &Actor,
        resource_kind: Option<&str>,
    ) -> Result<Vec<BalanceRow>, AdminFailure> {
        BudgetAdmin::my_balances(self, actor, resource_kind).await
    }

    async fn adjust(
        &self,
        actor: &Actor,
        req: AdjustRequest,
        idem_key: &str,
        request: &Value,
    ) -> Result<AdjustOutcome, AdminFailure> {
        BudgetAdmin::adjust(self, actor, req, idem_key, request).await
    }
}
