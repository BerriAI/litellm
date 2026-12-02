//! Contracts of subscription account management (design §8.23.20).

use std::future::Future;

use litellm_domain::ids::{OrgId, SubscriptionAccountId};
use litellm_domain::platform::subscription::AccountFields;

use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubscriptionStoreError {
    #[error("subscription account storage failed: {0}")]
    Db(String),
    #[error("stored subscription account data is unreadable: {0}")]
    Corrupt(String),
    /// The owner already has an account of this name, or of this provider account.
    #[error("the owner already has this account")]
    Duplicate,
    #[error("the account changed since it was read")]
    Conflict,
    /// No account of that id in the owner scope: missing and another owner's are one answer.
    #[error("no such account")]
    NotFound,
}

/// The fields an account is written with.
#[derive(Debug, Clone, PartialEq)]
pub struct AccountDraft {
    /// `None`: a gateway-wide account.
    pub org: Option<OrgId>,
    pub fields: AccountFields,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AccountRow {
    pub id: SubscriptionAccountId,
    pub version: u64,
    pub draft: AccountDraft,
}

/// Which accounts a read may return: every one, or only those of these organizations (a
/// gateway-wide account is then out of reach).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AccountVisibility {
    All,
    Orgs(Vec<OrgId>),
}

/// Management reads and writes of the accounts. Every write records its `audit_log` row and bumps
/// the owner scope's configuration revision in the same transaction.
pub trait SubscriptionAdminRepo: Send + Sync {
    /// The live account `id`; `NotFound` for a missing or deleted one.
    fn get(
        &self,
        id: SubscriptionAccountId,
    ) -> impl Future<Output = Result<AccountRow, SubscriptionStoreError>> + Send;

    /// The live accounts `visible` allows, ordered by id after `after`; the visibility is part of
    /// the query.
    fn list(
        &self,
        visible: &AccountVisibility,
        after: Option<SubscriptionAccountId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<AccountRow>, SubscriptionStoreError>> + Send;

    /// Every live account `visible` allows with the names of the model groups whose deployments
    /// the account covers (operator-entered accounts are few, so the read is not paged).
    fn usage_rows(
        &self,
        visible: &AccountVisibility,
    ) -> impl Future<Output = Result<Vec<(AccountRow, Vec<String>)>, SubscriptionStoreError>> + Send;

    fn create(
        &self,
        audit: &AuditEntry,
        id: SubscriptionAccountId,
        draft: &AccountDraft,
    ) -> impl Future<Output = Result<AccountRow, SubscriptionStoreError>> + Send;

    /// Replaces the account while it is at `expected_version`; the owner never changes.
    fn update(
        &self,
        audit: &AuditEntry,
        id: SubscriptionAccountId,
        expected_version: u64,
        draft: &AccountDraft,
    ) -> impl Future<Output = Result<AccountRow, SubscriptionStoreError>> + Send;

    /// Soft-deletes the account of the owner scope `scope` while it is at `expected_version`;
    /// past events stay marked as covered.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: SubscriptionAccountId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> impl Future<Output = Result<(), SubscriptionStoreError>> + Send;
}
