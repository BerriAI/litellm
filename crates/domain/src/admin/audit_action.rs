//! The vocabulary of `audit_log.action` (design §8.9, §8.11.8; plan P10 Task 5b, D9): dotted,
//! lowercase `<subject>.<verb>` names. The administration alert mapping of
//! `domain::alerting::events` matches on a subset of these strings.

use std::str::FromStr;

macro_rules! audit_actions {
    ($($variant:ident => $name:literal,)+) => {
        /// One audited administrative action.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum AuditAction {
            $($variant,)+
        }

        impl AuditAction {
            /// Every action, in declaration order.
            pub const ALL: &'static [AuditAction] = &[$(AuditAction::$variant,)+];

            /// The name stored in `audit_log.action`.
            pub fn as_str(self) -> &'static str {
                match self {
                    $(AuditAction::$variant => $name,)+
                }
            }
        }
    };
}

audit_actions! {
    OrganizationCreate => "organization.create",
    OrganizationUpdate => "organization.update",
    OrganizationDelete => "organization.delete",
    TeamCreate => "team.create",
    TeamUpdate => "team.update",
    TeamDelete => "team.delete",
    ProjectCreate => "project.create",
    ProjectUpdate => "project.update",
    ProjectDelete => "project.delete",
    UserCreate => "user.create",
    UserUpdate => "user.update",
    UserDisable => "user.disable",
    UserUnblock => "user.unblock",
    UserDelete => "user.delete",
    MembershipAdd => "membership.add",
    MembershipUpdate => "membership.update",
    MembershipRemove => "membership.remove",
    ServiceAccountCreate => "service_account.create",
    ServiceAccountUpdate => "service_account.update",
    ServiceAccountDelete => "service_account.delete",
    EndUserCreate => "end_user.create",
    EndUserUpdate => "end_user.update",
    EndUserBlock => "end_user.block",
    EndUserUnblock => "end_user.unblock",
    EndUserDelete => "end_user.delete",
    TagCreate => "tag.create",
    TagUpdate => "tag.update",
    TagDelete => "tag.delete",
    GrantCreate => "grant.create",
    GrantRevoke => "grant.revoke",
    LimitPolicySet => "limit_policy.set",
    LimitTemplateCreate => "limit_template.create",
    LimitTemplateUpdate => "limit_template.update",
    LimitTemplateDelete => "limit_template.delete",
    LimitTemplateAssign => "limit_template.assign",
    AccessGroupCreate => "access_group.create",
    AccessGroupUpdate => "access_group.update",
    AccessGroupDelete => "access_group.delete",
    AccessGroupMembersSet => "access_group.members_set",
    KeyCreate => "key.create",
    KeyUpdate => "key.update",
    KeyRotate => "key.rotate",
    KeyClaim => "key.claim",
    KeyRevoke => "key.revoke",
    KeyBlock => "key.block",
    KeyUnblock => "key.unblock",
    ModelGroupCreate => "model_group.create",
    ModelGroupUpdate => "model_group.update",
    ModelGroupDelete => "model_group.delete",
    DeploymentCreate => "deployment.create",
    DeploymentUpdate => "deployment.update",
    DeploymentDelete => "deployment.delete",
    DeploymentEnable => "deployment.enable",
    DeploymentDisable => "deployment.disable",
    CredentialCreate => "credential.create",
    CredentialUpdate => "credential.update",
    CredentialDelete => "credential.delete",
    PriceOverrideCreate => "price_override.create",
    PriceOverrideUpdate => "price_override.update",
    PriceOverrideDelete => "price_override.delete",
    CostAdjustmentCreate => "cost_adjustment.create",
    CostAdjustmentUpdate => "cost_adjustment.update",
    CostAdjustmentDelete => "cost_adjustment.delete",
    CatalogActivate => "catalog.activate",
    CatalogRollback => "catalog.rollback",
    CatalogRefresh => "catalog.refresh",
    SettingsUpdate => "settings.update",
    UiSettingsUpdate => "ui_settings.update",
    PassthroughCreate => "passthrough.create",
    PassthroughUpdate => "passthrough.update",
    PassthroughDelete => "passthrough.delete",
    ProviderSpecAttest => "provider_spec.attest",
    PluginCreate => "plugin.create",
    PluginUpdate => "plugin.update",
    PluginDelete => "plugin.delete",
    BudgetAdjust => "budget.adjust",
    BillingResolve => "billing.resolve",
    SpendExportCreate => "spend_export.create",
    RequestLogsBodyRead => "request_logs.body_read",
    RequestLogsErase => "request_logs.erase",
    SystemWarningAck => "system.warning_ack",
    KekRewrap => "kek.rewrap",
    MasterKeyBreakGlass => "master_key.break_glass",
}

/// A name that is not an [`AuditAction`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("`{0}` is not an audit action")]
pub struct UnknownAuditAction(pub String);

impl FromStr for AuditAction {
    type Err = UnknownAuditAction;

    fn from_str(name: &str) -> Result<AuditAction, UnknownAuditAction> {
        AuditAction::ALL
            .iter()
            .copied()
            .find(|action| action.as_str() == name)
            .ok_or_else(|| UnknownAuditAction(name.to_owned()))
    }
}
