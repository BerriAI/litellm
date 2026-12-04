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

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, shape};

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

/// The client address the gateway resolved for the request, whether it lies in the configured
/// internal ranges, and whether the peer is a trusted proxy.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ClientIpReply {
    pub client_ip: String,
    pub internal: bool,
    pub trusted_peer: bool,
}

async fn client_ip<Au: AdminAuthority>(
    State(st): State<Group<Au, InternalRanges>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let address = caller.ctx.client_ip;
    let internal = visible_by_network(NetworkExposure::InternalOnly, address, &st.service.0);
    Ok(ok(&shape(&ClientIpReply {
        client_ip: address.to_string(),
        internal,
        trusted_peer: caller.ctx.trusted_peer,
    })))
}
