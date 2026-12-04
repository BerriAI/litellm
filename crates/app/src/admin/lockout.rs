//! The self-lockout guard of the management API (design §8.21.9; plan P10 Task 6, OD-16): a write
//! that would take the caller's own address out of an allowlist that holds it needs a
//! confirmation (`X-Confirm-Lockout: true`), so one typo cannot cut off every administrator.

use std::net::IpAddr;

use ipnet::IpNet;
use litellm_domain::identity::network::{CidrLayers, allowed};

use super::failure::AdminFailure;

/// The calling client and whether it confirmed the risk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockoutCheck {
    pub client_ip: IpAddr,
    pub confirmed: bool,
}

/// What a write would do to the caller: its address and the allowlist that would exclude it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockoutRisk {
    pub client_ip: String,
    pub allowlist: Vec<String>,
}

impl From<LockoutRisk> for AdminFailure {
    fn from(risk: LockoutRisk) -> AdminFailure {
        AdminFailure::Lockout {
            client_ip: risk.client_ip,
            allowlist: risk.allowlist,
        }
    }
}

/// A risk when `client_ip` passes `before` but not `after` and the caller has not confirmed. A
/// caller that was outside the list already is not locked out by the change, and a confirmed change
/// goes through.
pub fn guard(
    client_ip: IpAddr,
    before: &CidrLayers,
    after: &CidrLayers,
    confirmed: bool,
) -> Result<(), LockoutRisk> {
    if confirmed || allowed(client_ip, before).is_err() || allowed(client_ip, after).is_ok() {
        return Ok(());
    }
    let nets = |layer: &Option<Vec<IpNet>>| {
        layer
            .iter()
            .flatten()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    };
    Err(LockoutRisk {
        client_ip: client_ip.to_string(),
        allowlist: nets(&after.platform),
    })
}
