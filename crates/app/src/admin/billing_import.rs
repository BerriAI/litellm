//! Ledger import for a point-in-time restore (design §8.7, §13.1): `billing:import`, only in
//! maintenance mode, idempotent by the original `operation_id` and `event_id`.
//!
//! Each record is validated against the ledger's rules before it is written: an amount must be
//! priced (an unpriced metered unit is refused), under the price version the operation was
//! admitted with, and equal to the cost it carries. A record the database already holds is
//! `already_imported`, one whose keys are taken by other content is a `conflict` and nothing is
//! overwritten; every record is its own transaction with its own audit row.

use litellm_domain::authz::{
    Action, Caller, Decision, Role, RoleGrant, RoleScope, Subject, Target, authorize,
};
use litellm_domain::billing::{
    ChargePolicy, OperationRole, SettlementBasis, SettlementContract, UsageOrigin,
};
use litellm_domain::ids::{EventId, OperationId};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceKind;
use litellm_ports::billing_import::{BillingImportRepo, ImportError, ImportOutcome};
pub use litellm_ports::billing_import::{EXTRA_SCOPE_KINDS, ImportedOperation, ImportedScope};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{
    IdemOutcome, IdempotencyKey, IdempotencyLedger, RequiredPolicy, principal_id,
};
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};

use super::failure::AdminFailure;
use super::idempotent::{request_digest, resolve};
use super::tenancy::audit_entry;

/// What importing one record came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportItemStatus {
    Imported,
    AlreadyImported,
    /// Other content owns one of the record's keys; the code names which.
    Conflict(&'static str),
    /// The record breaks a ledger rule or refers to a row this database lacks; nothing written.
    Refused(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportItemResult {
    pub index: usize,
    pub operation_id: OperationId,
    pub status: ImportItemStatus,
}

impl ImportItemResult {
    pub fn to_json(&self) -> Value {
        let (status, reason) = match &self.status {
            ImportItemStatus::Imported => ("imported", None),
            ImportItemStatus::AlreadyImported => ("already_imported", None),
            ImportItemStatus::Conflict(code) => ("conflict", Some((*code).to_owned())),
            ImportItemStatus::Refused(reason) => ("refused", Some(reason.clone())),
        };
        json!({
            "index": self.index,
            "operation_id": self.operation_id.to_string(),
            "status": status,
            "reason": reason,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BillingImportError {
    #[error(transparent)]
    Admin(#[from] AdminFailure),
    /// 409 `not_in_maintenance`: imports run only while `billing.maintenance` is on.
    #[error("billing imports run only in maintenance mode")]
    NotInMaintenance,
    /// A batch holds 1 to `max` records.
    #[error("a batch holds 1 to {max} records")]
    BatchSize { max: usize },
}

/// The ledger import use case.
pub struct BillingImport<R, I, G> {
    repo: R,
    idempotency: I,
    ids: G,
    maintenance: bool,
    max_items: usize,
}

/// What the HTTP layer needs from the import.
pub trait BillingImportFlows: Send + Sync + 'static {
    /// Imports `batch` under the caller's idempotency key; the reply is the stored original when
    /// the same request was answered before.
    fn import(
        &self,
        actor: &Actor,
        idem_key: &str,
        request: &Value,
        batch: Vec<ImportedOperation>,
    ) -> impl std::future::Future<Output = Result<Value, BillingImportError>> + Send;
}

impl<R: BillingImportRepo, I: IdempotencyLedger, G: IdGen> BillingImport<R, I, G> {
    pub fn new(repo: R, idempotency: I, ids: G, maintenance: bool, max_items: usize) -> Self {
        Self {
            repo,
            idempotency,
            ids,
            maintenance,
            max_items,
        }
    }

    /// The actor of the command line import: the user with this email, who must be active and
    /// hold the `platform_admin` platform role in the database. Authorization still runs in
    /// [`BillingImport::import`].
    pub async fn platform_admin_actor(&self, email: &str) -> Result<Actor, BillingImportError> {
        let user = self
            .repo
            .active_platform_admin(email)
            .await
            .map_err(|error| {
                tracing::error!(%error, "the import actor could not be looked up");
                AdminFailure::Persistence
            })?
            .ok_or(AdminFailure::Forbidden)?;
        Ok(Actor {
            subject: Subject {
                caller: Caller::Session { user },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            audit_id: user.to_string(),
        })
    }

    fn check(&self, actor: &Actor, items: usize) -> Result<(), BillingImportError> {
        if authorize(&actor.subject, &Action::ImportBilling, &Target::default()) != Decision::Allow
        {
            return Err(AdminFailure::Forbidden.into());
        }
        if !self.maintenance {
            return Err(BillingImportError::NotInMaintenance);
        }
        if items == 0 || items > self.max_items {
            return Err(BillingImportError::BatchSize {
                max: self.max_items,
            });
        }
        Ok(())
    }

    /// Imports `batch`, one transaction per record, in order. Authorization, maintenance mode
    /// and the batch size are checked before any record is touched; a storage failure stops the
    /// batch (what was written stays, a retry finds it `already_imported`).
    pub async fn import(
        &self,
        actor: &Actor,
        batch: &[ImportedOperation],
    ) -> Result<Vec<ImportItemResult>, BillingImportError> {
        self.check(actor, batch.len())?;
        let mut results = Vec::with_capacity(batch.len());
        for (index, item) in batch.iter().enumerate() {
            let status = match validate(item) {
                Err(reason) => {
                    tracing::warn!(event = "billing_import_refused", operation = %item.operation_id, reason);
                    ImportItemStatus::Refused(reason.to_owned())
                }
                Ok(()) => self.import_one(actor, item).await?,
            };
            results.push(ImportItemResult {
                index,
                operation_id: item.operation_id,
                status,
            });
        }
        Ok(results)
    }

    async fn import_one(
        &self,
        actor: &Actor,
        item: &ImportedOperation,
    ) -> Result<ImportItemStatus, BillingImportError> {
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        match self.repo.import_operation(&audit, item).await {
            Ok(ImportOutcome::Imported) => {
                tracing::info!(event = "billing_imported", operation = %item.operation_id, amount = %item.amount.amount());
                Ok(ImportItemStatus::Imported)
            }
            Ok(ImportOutcome::AlreadyImported) => Ok(ImportItemStatus::AlreadyImported),
            Ok(ImportOutcome::Conflict(conflict)) => {
                tracing::warn!(event = "billing_import_conflict", operation = %item.operation_id, conflict = conflict.code());
                Ok(ImportItemStatus::Conflict(conflict.code()))
            }
            Err(ImportError::UnknownReference(reason) | ImportError::Rejected(reason)) => {
                tracing::warn!(event = "billing_import_refused", operation = %item.operation_id, reason);
                Ok(ImportItemStatus::Refused(reason.to_owned()))
            }
            Err(ImportError::Persistence(error)) => {
                tracing::error!(event = "billing_import_failed", operation = %item.operation_id, %error);
                Err(AdminFailure::Persistence.into())
            }
        }
    }
}

/// The ledger rules of a record, before anything is written.
fn validate(item: &ImportedOperation) -> Result<(), &'static str> {
    OperationRole::from_parts(&item.role, item.attached_role.as_deref())
        .map_err(|_| "role is not an operation role")?;
    item.charge_policy
        .parse::<ChargePolicy>()
        .map_err(|_| "charge_policy is not a charge policy")?;
    item.origin
        .parse::<UsageOrigin>()
        .map_err(|_| "origin is not a usage origin")?;
    let contract = item
        .settlement_contract
        .parse::<SettlementContract>()
        .map_err(|_| "settlement_contract is not a settlement contract")?;
    item.resource_kind
        .parse::<ResourceKind>()
        .map_err(|_| "resource_kind is not a resource kind")?;
    if item
        .extra_scopes
        .iter()
        .any(|scope| !EXTRA_SCOPE_KINDS.contains(&scope.kind.as_str()) || scope.id.is_empty())
    {
        return Err(
            "an extra scope is not a model_group, mcp_server, agent_session or shadow_eval_job",
        );
    }
    let basis = item
        .settlement_basis
        .as_deref()
        .map(str::parse::<SettlementBasis>)
        .transpose()
        .map_err(|_| "settlement_basis is not a settlement basis")?;
    let resolved = match (item.status.as_str(), basis) {
        ("settled", Some(_)) => false,
        ("resolved", None) => true,
        _ => return Err("status and settlement_basis disagree"),
    };
    if item.amount.is_negative() || item.upper_bound.is_negative() {
        return Err("an amount is never negative");
    }
    if item.terminal_at < item.event_at {
        return Err("terminal_at is before event_at");
    }
    price_rules(item, contract, basis, resolved)
}

/// The price version rules of `cost` and `amount` (design §6.4): the cost is priced under the
/// price version of the admission, no non-zero meter lacks a price, the amount is the cost
/// total, and a total that is not zero comes from priced lines (only a price contract and a
/// manual resolution carry an amount without lines).
fn price_rules(
    item: &ImportedOperation,
    contract: SettlementContract,
    basis: Option<SettlementBasis>,
    resolved: bool,
) -> Result<(), &'static str> {
    let cost = &item.cost;
    if cost.price_version != item.price_version {
        return Err("the cost is priced under another price version than the admission");
    }
    if !cost.price_missing.is_empty() {
        return Err("a metered unit has no price");
    }
    if cost.total != item.amount {
        return Err("the amount differs from the cost total");
    }
    if basis == Some(SettlementBasis::ProvenZero) && item.amount != Money::ZERO {
        return Err("a proven-zero settlement carries a non-zero amount");
    }
    if cost.lines.is_empty() {
        let unpriced =
            item.amount != Money::ZERO && contract == SettlementContract::Metered && !resolved;
        return if unpriced {
            Err("a metered amount has no priced lines")
        } else {
            Ok(())
        };
    }
    let mut sum = Money::ZERO;
    for line in &cost.lines {
        sum = sum
            .checked_add(line.amount)
            .map_err(|_| "the line amounts overflow")?;
    }
    if sum != cost.total {
        return Err("the cost total differs from the sum of its lines");
    }
    Ok(())
}

impl<R, I, G> BillingImportFlows for BillingImport<R, I, G>
where
    R: BillingImportRepo + 'static,
    I: IdempotencyLedger + 'static,
    G: IdGen + 'static,
{
    async fn import(
        &self,
        actor: &Actor,
        idem_key: &str,
        request: &Value,
        batch: Vec<ImportedOperation>,
    ) -> Result<Value, BillingImportError> {
        self.check(actor, batch.len())?;
        let key = resolve(RequiredPolicy::Required, Some(idem_key))?
            .ok_or(AdminFailure::IdempotencyKeyRequired)?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key,
            request_sha256: request_digest("billing-import", None, request),
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of a billing import failed");
                return Err(AdminFailure::Persistence.into());
            }
            Ok(IdemOutcome::Fresh) => {}
            Ok(IdemOutcome::Mismatch) => return Err(AdminFailure::IdempotencyMismatch.into()),
            Ok(IdemOutcome::Replay { status: 0, .. }) => {
                return Err(AdminFailure::IdempotencyInProgress.into());
            }
            Ok(IdemOutcome::Replay {
                body: Some(body), ..
            }) => return Ok(body),
            Ok(IdemOutcome::Replay { body: None, .. }) => {
                return Err(AdminFailure::Persistence.into());
            }
        }
        let results = match BillingImport::import(self, actor, &batch).await {
            Ok(results) => results,
            Err(error) => {
                self.abandon(&record).await;
                return Err(error);
            }
        };
        let reply =
            json!({"results": results.iter().map(ImportItemResult::to_json).collect::<Vec<_>>()});
        if let Err(error) = self.idempotency.complete(&record, 200, &reply).await {
            tracing::error!(%error, "the idempotency record of a billing import was not completed");
            self.abandon(&record).await;
            return Err(AdminFailure::Persistence.into());
        }
        Ok(reply)
    }
}

impl<R, I, G> BillingImport<R, I, G>
where
    I: IdempotencyLedger,
{
    /// Hands the key back when the request could not be answered; a retry then runs again and
    /// finds every written record `already_imported`.
    async fn abandon(&self, record: &IdempotencyKey) {
        if let Err(error) = self.idempotency.abandon(record).await {
            tracing::error!(%error, "an idempotency record could not be released");
        }
    }
}
