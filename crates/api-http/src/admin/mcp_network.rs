//! `GET /admin/v1/network/client-ip` (design §8.10.5, §8.10.15): the client address the gateway
//! resolved for this request through its trusted proxies, and whether it lies in the configured
//! internal ranges, so an operator can see which `internal_only` servers a caller would reach.
//! The address is the one request context resolution produced: a forwarding header of a peer that
//! is not a trusted proxy never changes it.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use ipnet::IpNet;
use litellm_domain::mcp::exposure::visible_by_network;
use litellm_domain::mcp::server::NetworkExposure;
use serde_json::json;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::ok;

/// The ranges `mcp.internal_cidrs` names.
pub struct InternalRanges(pub Vec<IpNet>);

pub fn router<Au>(auth: Au, ranges: Arc<InternalRanges>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
{
    Router::new()
        .route("/admin/v1/network/client-ip", get(client_ip::<Au>))
        .with_state(Group {
            auth,
            service: ranges,
            edge,
        })
}

async fn client_ip<Au: AdminAuthority>(
    State(st): State<Group<Au, InternalRanges>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let address = caller.ctx.client_ip;
    let internal = visible_by_network(NetworkExposure::InternalOnly, address, &st.service.0);
    Ok(ok(&json!({
        "client_ip": address.to_string(),
        "internal": internal,
        "trusted_peer": caller.ctx.trusted_peer,
    })))
}
