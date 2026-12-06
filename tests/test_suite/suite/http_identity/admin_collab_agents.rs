//! The agent registry routes (`/admin/v1/agents`) of the sample rig, wired as production wires them
//! (`agents_admin_routes` in `crates/server/src/p9_wiring.rs`): the real repository sealing under
//! the system team's data key, the real search-model source and the real URL policy of the
//! service; only what leaves the process or needs a data plane is a stand-in.
//!
//! D2 exception: the outbound client answers a kill switch and a card discovery itself (the
//! agents of an organization may reach public addresses only, and the rig has no network), the
//! credential store knows no credential (no sample refers to one) and the embedder is the
//! "no data plane" refusal of an instance that does not serve inference. The identity routes
//! (`PUT` and `DELETE /admin/v1/agents/{id}/identity`) are mounted by
//! `admin_routing_subscriptions::routes`.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use futures_util::future::BoxFuture;
use litellm_api_http::admin::agents;
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::agents::{
    AgentCredentials, AgentDeps, AgentService, AgentTimeouts, CredentialOwner,
    CredentialsUnavailable, SystemTeamSealer,
};
use litellm_app::config::SnapshotHandle;
use litellm_app::router::smart::Embedder;
use litellm_app::subcall::{EmbedReply, SubCallError, SubCallParent};
use litellm_domain::ids::CredentialId;
use litellm_infra_postgres::agents::{PgAgentGrants, PgAgentRepo, PgSearchModels};
use litellm_ports::platform::{AgentOutbound, OutboundCall, OutboundFailure, OutboundReply};
use litellm_util::secret::SecretValue;

use super::Base;
use super::admin_collab::team_sealer;

/// The card a discovery finds at the address the sample names.
const CARD: &str =
    r#"{"name":"samples-remote","description":"served by the sample rig","skills":[]}"#;

/// Answers every call: a card for a read, an acknowledgement for the kill switch.
struct SampleOutbound;

impl AgentOutbound for SampleOutbound {
    fn send<'a>(
        &'a self,
        call: &'a OutboundCall,
    ) -> BoxFuture<'a, Result<OutboundReply, OutboundFailure>> {
        Box::pin(async move {
            let body = if call.method == http::Method::GET {
                CARD
            } else {
                r#"{"stopped":true}"#
            };
            Ok(OutboundReply {
                status: 200,
                body: Bytes::from_static(body.as_bytes()),
            })
        })
    }
}

/// No credential exists: an agent that refers to one is refused, as it is where none was made.
struct NoCredentials;

impl AgentCredentials for NoCredentials {
    fn owner(
        &self,
        _: CredentialId,
    ) -> BoxFuture<'_, Result<Option<CredentialOwner>, CredentialsUnavailable>> {
        Box::pin(async { Ok(None) })
    }

    fn open_secret(
        &self,
        _: CredentialId,
    ) -> BoxFuture<'_, Result<SecretValue, CredentialsUnavailable>> {
        Box::pin(async { Err(CredentialsUnavailable) })
    }
}

/// The embedder of an instance without a data plane.
struct NoDataPlane;

impl Embedder for NoDataPlane {
    fn embed<'a>(
        &'a self,
        _: &'a SubCallParent,
        _: &'a str,
        _: Vec<String>,
        _: Duration,
    ) -> BoxFuture<'a, Result<EmbedReply, SubCallError>> {
        Box::pin(async { Err(SubCallError::Internal("no_data_plane")) })
    }
}

/// The agent routes over `base`, for the rig that merges them.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    snapshot: SnapshotHandle,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let sealer = SystemTeamSealer::new(
        Arc::new(team_sealer(base, snapshot.clone())),
        snapshot.clone(),
    );
    let service = AgentService::new(
        AgentDeps {
            repo: PgAgentRepo::new(&base.pools, sealer),
            grants: Arc::new(PgAgentGrants::new(&base.pools)),
            outbound: SampleOutbound,
            credentials: NoCredentials,
            embedder: NoDataPlane,
            models: PgSearchModels::new(&base.pools),
            ids: UlidGen,
        },
        snapshot,
        AgentTimeouts::default(),
    );
    agents::router(auth, Arc::new(service), edge)
}
