//! Sending a provider request (§7.2, §8.14): the deployment's scope picks the URL policy, the
//! pooled client is bound to the deployment's origin, and failures become `UpstreamError`.
//! A K8s Service endpoint (§8.14.1) sends each attempt to one pod picked from DNS.

use std::net::IpAddr;

use bytes::Bytes;
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::policy::{Endpoint, K8sEndpoint, PodSelection};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::record::{AttemptRecording, AttemptTag};
use litellm_infra_http::{
    ClientTimeouts, Egress, HttpClients, HttpError, OutboundClient, OutboundResponse,
    PolicyViolation, PoolKey, TlsProfile, UploadBody, UrlPolicy,
};
use litellm_ports::provider::{Call, DeploymentView, UpstreamError, recording_request};

use crate::error::transport_error;

const PURPOSE: &str = "provider";
const VENDOR_PURPOSE: &str = "provider_vendor_url";

/// What picks the pod of a K8s Service endpoint for one attempt: the caller's session id (never
/// a generated one) and the attempt's index, which walks the rendezvous ranking on retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PodRoute<'a> {
    pub session: Option<&'a str>,
    pub attempt_index: u16,
}

impl<'a> PodRoute<'a> {
    /// The route of one attempt, shared by every adapter (E-T20-1 ④); a call without a session id
    /// rotates over the pods, as §8.14.1 allows.
    pub fn of<Req>(call: &Call<'a, Req>) -> PodRoute<'a> {
        PodRoute {
            session: call.session_id,
            attempt_index: call.attempt_index,
        }
    }
}

/// The pod a K8s Service attempt went to and how many pods DNS offered (§8.14.1
/// `routing_decision.k8s`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PodPick {
    pub pod: IpAddr,
    pub pod_count: usize,
}

/// A request body the transport sends whole, or one it streams.
pub enum Outgoing {
    Buffered(http::Request<Bytes>),
    Streamed(http::Request<UploadBody>),
}

impl From<http::Request<Bytes>> for Outgoing {
    fn from(req: http::Request<Bytes>) -> Outgoing {
        Outgoing::Buffered(req)
    }
}

impl From<http::Request<UploadBody>> for Outgoing {
    fn from(req: http::Request<UploadBody>) -> Outgoing {
        Outgoing::Streamed(req)
    }
}

/// An upload over its cap is the tenant's request being too large, and the upstream has seen part
/// of it.
fn upload_error(err: &HttpError) -> UpstreamError {
    match err {
        HttpError::BodyTooLarge { .. } => UpstreamError {
            class: UpstreamErrorClass::BadRequest,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: true,
        },
        other => transport_error(other),
    }
}

/// A response and, for a K8s Service endpoint, the pod that served it.
#[derive(Debug)]
pub struct Sent {
    pub response: OutboundResponse,
    pub k8s: Option<PodPick>,
}

#[derive(Debug, Clone)]
enum Route {
    Url {
        key: PoolKey,
        policy: UrlPolicy,
        egress: Egress,
    },
    K8s {
        ep: K8sEndpoint,
        deployment: DeploymentId,
        /// Present only for `PodSelection::SessionAffinity`.
        session: Option<String>,
        attempt_index: u16,
    },
}

/// The outbound path of one deployment. Redirects are returned to the caller, never followed.
#[derive(Debug, Clone)]
pub struct Transport {
    http: HttpClients,
    route: Route,
    /// The deployment and attempt index the exchanges of this transport are recorded under.
    attempt: (DeploymentId, u16),
}

impl Transport {
    /// `global_policy` applies to gateway-wide deployments only; an organization's deployment
    /// reaches public addresses only (E-T9-1 ⑦) and connects directly, never through the outbound
    /// proxy, so the one lookup that is checked is the one connected to (E-T5-2). The pool is per
    /// deployment and refuses any origin but the deployment's own. A K8s Service endpoint is
    /// refused on an organization's deployment (§8.14.1: global deployments only).
    pub fn new(
        http: HttpClients,
        global_policy: UrlPolicy,
        d: &DeploymentView<'_>,
        pod_route: PodRoute<'_>,
    ) -> Result<Transport, UpstreamError> {
        if let Endpoint::K8sService(ep) = &d.row.endpoint {
            if d.row.owner_org.is_some() {
                return Err(transport_error(&PolicyViolation::K8sNotGlobal.into()));
            }
            let session = match ep.selection {
                PodSelection::SessionAffinity => pod_route.session.map(str::to_owned),
                PodSelection::RoundRobin => None,
            };
            let route = Route::K8s {
                ep: ep.clone(),
                deployment: d.row.id,
                session,
                attempt_index: pod_route.attempt_index,
            };
            return Ok(Transport {
                http,
                route,
                attempt: (d.row.id, pod_route.attempt_index),
            });
        }
        let origin = PoolKey::origin_of(d.base_url).ok_or(UpstreamError {
            class: UpstreamErrorClass::Server,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        })?;
        let (policy, egress) = match d.row.owner_org {
            None => (global_policy, Egress::Configured),
            Some(_) => {
                let egress = http
                    .org_egress(d.base_url)
                    .map_err(|err| transport_error(&err))?;
                (UrlPolicy::public_only(), egress)
            }
        };
        let key = PoolKey {
            purpose: PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: Some(d.row.id.to_string()),
        };
        let route = Route::Url {
            key,
            policy,
            egress,
        };
        Ok(Transport {
            http,
            route,
            attempt: (d.row.id, pod_route.attempt_index),
        })
    }

    /// The outbound path to `url`, an address the upstream named (a presigned upload, a result
    /// location): the deployment's URL policy and egress apply to its origin, and its pool is its
    /// own and carries no deployment credential, so nothing of the deployment is sent to it.
    pub fn for_vendor_url(
        http: HttpClients,
        global_policy: UrlPolicy,
        d: &DeploymentView<'_>,
        attempt_index: u16,
        url: &url::Url,
    ) -> Result<Transport, UpstreamError> {
        let origin = PoolKey::origin_of(url).ok_or(UpstreamError {
            class: UpstreamErrorClass::Server,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        })?;
        let (policy, egress) = match d.row.owner_org {
            None => (global_policy, Egress::Configured),
            Some(_) => {
                let egress = http.org_egress(url).map_err(|err| transport_error(&err))?;
                (UrlPolicy::public_only(), egress)
            }
        };
        let key = PoolKey {
            purpose: VENDOR_PURPOSE.to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: None,
        };
        Ok(Transport {
            http,
            route: Route::Url {
                key,
                policy,
                egress,
            },
            attempt: (d.row.id, attempt_index),
        })
    }

    /// This transport with `tls` for its origin. A K8s route keeps its pod clients.
    pub fn with_tls(mut self, tls: TlsProfile) -> Transport {
        if let Route::Url { key, .. } = &mut self.route {
            key.tls = tls;
        }
        self
    }

    /// Sends `req`, connecting within `timeouts.connect` and with no total limit: callers bound
    /// the attempt with `crate::deadline`. A failure to connect, or a K8s Service without pods,
    /// is `Connection, sent = false`.
    pub async fn send(
        &self,
        req: impl Into<Outgoing>,
        timeouts: &Timeouts,
    ) -> Result<Sent, UpstreamError> {
        let limits = ClientTimeouts {
            connect: timeouts.connect,
            total: None,
        };
        let (client, k8s) = self
            .client(limits)
            .await
            .map_err(|err| transport_error(&err))?;
        let response = match req.into() {
            Outgoing::Buffered(req) => match self.recording() {
                Some(recording) => client.send_recorded(req, recording).await,
                None => client.send(req).await,
            }
            .map_err(|err| transport_error(&err))?,
            Outgoing::Streamed(req) => client
                .send_stream(req)
                .await
                .map_err(|err| upload_error(&err))?,
        };
        Ok(Sent { response, k8s })
    }

    /// The recording of one send: only while recording is on and for a buffered body (an upload
    /// streams and is not recorded). It is tagged with the gateway request the call runs within
    /// (`within_request`), or a fresh id when it belongs to none; every send of an attempt
    /// (polls, vendor URLs) gets a name of its own.
    fn recording(&self) -> Option<AttemptRecording> {
        let (deployment, attempt_index) = self.attempt;
        self.http.recording(AttemptTag {
            request_id: recording_request(),
            attempt_index: u32::from(attempt_index),
            deployment,
        })
    }

    async fn client(
        &self,
        limits: ClientTimeouts,
    ) -> Result<(OutboundClient, Option<PodPick>), HttpError> {
        match &self.route {
            Route::Url {
                key,
                policy,
                egress,
            } => {
                let client = self
                    .http
                    .client_with(key.clone(), policy.clone(), limits, *egress)?;
                Ok((client, None))
            }
            Route::K8s {
                ep,
                deployment,
                session,
                attempt_index,
            } => {
                let discovery = self.http.k8s();
                let pods = discovery.pods(*deployment, ep).await?;
                let pod = discovery
                    .select(*deployment, &pods, session.as_deref(), *attempt_index)
                    .ok_or(PolicyViolation::NoAddresses)?;
                let client = self.http.k8s_client(ep, *deployment, pod, limits)?;
                let pick = PodPick {
                    pod,
                    pod_count: pods.len(),
                };
                Ok((client, Some(pick)))
            }
        }
    }
}
