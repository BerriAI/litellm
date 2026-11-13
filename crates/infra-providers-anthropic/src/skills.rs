//! `SkillsProvider` on Anthropic's API: `POST /v1/skills` (multipart, `files[]`), `GET` and
//! `DELETE /v1/skills/{id}`. A call without credentials is refused, never sent with the host's
//! identity.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::Timeouts;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_infra_providers_core::exchange::{body_of, build_request, parse_json, refused};
use litellm_infra_providers_core::form::{Form, read_parts};
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, Capabilities, CostBoundProvider, Created, DeleteOutcome, DeploymentView, FamilyPorts,
    FrozenRequest, ParamMatrix, ProtocolSet, Provider, ProviderFuture, ProviderId, ProviderPorts,
    ProviderResourceRef, ResolvedCredentials, SkillsProvider, Upload, UpstreamError,
};
use litellm_protocol::skills;
use url::Url;

const VERSION_HEADER: &str = "anthropic-version";
const VERSION_PARAM: &str = "anthropic_version";
const DEFAULT_VERSION: &str = "2023-06-01";
const FILE_FIELDS: [&str; 2] = ["files[]", "files"];
const UPLOAD_FIELD: &str = "files[]";
const COLLECTION: &str = "skills";
pub(crate) const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;
const PROVEN_ZERO: [u16; 5] = [400, 401, 403, 404, 429];

#[derive(Clone)]
pub struct SkillsDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments.
    pub global_policy: UrlPolicy,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

pub struct SkillsAdapter {
    pub(crate) deps: SkillsDeps,
}

impl SkillsAdapter {
    pub fn new(deps: SkillsDeps) -> SkillsAdapter {
        SkillsAdapter { deps }
    }

    /// The families this adapter serves: skills management and the Files API.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                files: Some(Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::FilesProvider>),
                batches: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::BatchesProvider>
                ),
                skills: Some(Arc::clone(&adapter) as Arc<dyn SkillsProvider>),
                ..FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    pub(crate) fn request(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        method: Method,
        path: &[&str],
        payload: Option<(HeaderValue, Bytes)>,
        route: PodRoute<'_>,
    ) -> Result<(Transport, http::Request<Bytes>), UpstreamError> {
        let mut url: Url = d.base_url.clone();
        url.set_query(None);
        url.set_fragment(None);
        url.path_segments_mut()
            .map_err(|()| refused(UpstreamErrorClass::Server))?
            .pop_if_empty()
            .extend(["v1"])
            .extend(path);
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        let version = d
            .provider_params
            .get(VERSION_PARAM)
            .map_or(DEFAULT_VERSION, String::as_str);
        headers.insert(
            HeaderName::from_static(VERSION_HEADER),
            HeaderValue::from_str(version).map_err(|_| refused(UpstreamErrorClass::Server))?,
        );
        let body = match payload {
            Some((content_type, body)) => {
                headers.insert(CONTENT_TYPE, content_type);
                body
            }
            None => Bytes::new(),
        };
        match credentials {
            ResolvedCredentials::Header { name, value } => {
                let mut value = HeaderValue::from_str(value.expose())
                    .map_err(|_| refused(UpstreamErrorClass::Auth))?;
                value.set_sensitive(true);
                headers.insert(name.clone(), value);
            }
            _ => return Err(refused(UpstreamErrorClass::Auth)),
        }
        let request = build_request(method, &url, headers, body)?;
        let transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            d,
            route,
        )?;
        Ok((transport, request))
    }

    pub(crate) async fn exchange<T: serde::de::DeserializeOwned>(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        method: Method,
        path: &[&str],
        payload: Option<(HeaderValue, Bytes)>,
        attempt: Attempt<'_>,
    ) -> Result<T, UpstreamError> {
        let (transport, request) =
            self.request(d, credentials, method, path, payload, attempt.route)?;
        let (_, body) = body_of(
            &transport,
            request,
            &attempt.timeouts,
            attempt.budget,
            self.deps.clock.now(),
            &[],
        )
        .await?;
        parse_json(&body)
    }
}

/// The limits of one attempt.
pub(crate) struct Attempt<'a> {
    pub(crate) route: PodRoute<'a>,
    pub(crate) timeouts: Timeouts,
    pub(crate) budget: Instant,
}

impl Attempt<'_> {
    pub(crate) fn bare() -> Attempt<'static> {
        let timeouts = Timeouts::default();
        Attempt {
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
            timeouts,
            budget: Instant::now()
                .checked_add(timeouts.total_non_stream)
                .unwrap_or_else(Instant::now),
        }
    }
}

impl Provider for SkillsAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(crate::PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: std::collections::BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl CostBoundProvider for SkillsAdapter {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "cost",
            reason: "protocol_not_served",
        })
    }
}

impl SkillsProvider for SkillsAdapter {
    fn create_on<'a>(
        &'a self,
        call: Call<'a, Upload<skills::CreateRequest>>,
    ) -> ProviderFuture<'a, Created<skills::Skill>> {
        Box::pin(async move {
            let attempt = Attempt {
                route: PodRoute::of(&call),
                timeouts: call.timeouts,
                budget: call.request_budget,
            };
            let (d, credentials) = (call.deployment, call.credentials);
            let Upload { fields, files } = call.request;
            let mut parts = read_parts(files, &FILE_FIELDS, MAX_UPLOAD_BYTES).await?;
            if parts.is_empty() {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            for part in &mut parts {
                UPLOAD_FIELD.clone_into(&mut part.field);
            }
            let boundary = format!("litellm-{}", self.deps.ids.ulid());
            let form = Form::new(&boundary)
                .fields(&fields)
                .map_err(|_| refused(UpstreamErrorClass::Server))?;
            let payload = parts
                .iter()
                .fold(form, |form, part| form.file(part))
                .finish()?;
            let skill: skills::Skill = self
                .exchange(
                    d,
                    credentials,
                    Method::POST,
                    &[COLLECTION],
                    Some(payload),
                    attempt,
                )
                .await?;
            Ok(Created {
                reference: ProviderResourceRef::new(&skill.id),
                view: skill,
            })
        })
    }

    fn get_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        skill: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, skills::Skill> {
        Box::pin(async move {
            self.exchange(
                d,
                c,
                Method::GET,
                &[COLLECTION, skill.expose()],
                None,
                Attempt::bare(),
            )
            .await
        })
    }

    fn delete_on<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        skill: &'a ProviderResourceRef,
    ) -> ProviderFuture<'a, DeleteOutcome> {
        Box::pin(async move {
            let deleted: Result<serde::de::IgnoredAny, UpstreamError> = self
                .exchange(
                    d,
                    c,
                    Method::DELETE,
                    &[COLLECTION, skill.expose()],
                    None,
                    Attempt::bare(),
                )
                .await;
            match deleted {
                Ok(_) => Ok(DeleteOutcome::Deleted),
                Err(err) if err.status == Some(404) => Ok(DeleteOutcome::AlreadyGone),
                Err(err) => Err(err),
            }
        })
    }
}
