//! Platform features of design §8.23 and §8.24 (P9).

pub mod decisions;
pub mod error;
pub mod memory;
pub mod skills;
pub mod workflows;

use litellm_domain::authz::{Role, RoleScope, Subject};

use crate::auth::Principal;

/// The identity text a platform resource records as its owner: the user, else the service
/// account, else the key.
pub(crate) fn principal_id(principal: &Principal) -> Option<String> {
    principal
        .user
        .map(|user| format!("user:{user}"))
        .or_else(|| {
            principal
                .service_account
                .map(|account| format!("service_account:{account}"))
        })
        .or_else(|| principal.key.map(|key| format!("key:{key}")))
}

pub(crate) fn holds_role(subject: &Subject, role: Role, scope: RoleScope) -> bool {
    subject
        .grants
        .iter()
        .any(|grant| grant.role == role && grant.scope == scope)
}
