//! The test-connection check of a search tool (design §8.23.9). It never sends a query: a probe
//! would be a billable vendor call, and an administrator is an actor that cannot pass admission.
//! It decides what can be decided without the vendor: that the provider serves search, that the
//! base address passes the URL policy, that the catalog prices one query, and that the credential
//! opens.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};

use litellm_domain::ids::SearchToolId;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::platform::SearchToolRepo;
use litellm_ports::provider::{PriceLookup, ProviderId, ProviderRegistry};
use litellm_ports::tenancy::Actor;

use super::SearchToolError;
use super::caller::{api_base, deployment_of, price_version, priced};
use super::service::SearchToolService;
use crate::config::SnapshotHandle;
use crate::inference::CredentialResolver;

/// How long an administrator waits between two checks of the same tool.
const COOLDOWN_SECONDS: i64 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeCheck {
    Provider,
    BaseUrl,
    Price,
    Credential,
}

impl ProbeCheck {
    pub fn name(self) -> &'static str {
        match self {
            ProbeCheck::Provider => "provider",
            ProbeCheck::BaseUrl => "base_url",
            ProbeCheck::Price => "price",
            ProbeCheck::Credential => "credential",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeReport {
    Ready { provider: String, base_host: String },
    Failed { check: ProbeCheck },
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProbeError {
    #[error(transparent)]
    Tool(#[from] SearchToolError),
    #[error("the tool was checked a moment ago")]
    RateLimited { retry_after_seconds: u64 },
}

pub trait SearchToolProbes: Send + Sync + 'static {
    fn probe(
        &self,
        actor: &Actor,
        id: SearchToolId,
    ) -> impl Future<Output = Result<ProbeReport, ProbeError>> + Send;
}

pub struct SearchToolProbe<R, G> {
    tools: Arc<SearchToolService<R, G>>,
    providers: Arc<ProviderRegistry>,
    credentials: Arc<dyn CredentialResolver>,
    prices: Arc<dyn PriceLookup>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    last: Mutex<BTreeMap<SearchToolId, jiff::Timestamp>>,
}

impl<R: SearchToolRepo, G: IdGen> SearchToolProbe<R, G> {
    pub fn new(
        tools: Arc<SearchToolService<R, G>>,
        providers: Arc<ProviderRegistry>,
        credentials: Arc<dyn CredentialResolver>,
        prices: Arc<dyn PriceLookup>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
    ) -> SearchToolProbe<R, G> {
        SearchToolProbe {
            tools,
            providers,
            credentials,
            prices,
            snapshot,
            clock,
            last: Mutex::new(BTreeMap::new()),
        }
    }

    fn claim(&self, id: SearchToolId) -> Result<(), ProbeError> {
        let now = self.clock.now();
        let cooldown = jiff::SignedDuration::from_secs(COOLDOWN_SECONDS);
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        last.retain(|_, at| now.duration_since(*at) < cooldown);
        if let Some(at) = last.get(&id) {
            let waited = now.duration_since(*at).as_secs();
            let remaining = COOLDOWN_SECONDS.saturating_sub(waited).max(1);
            return Err(ProbeError::RateLimited {
                retry_after_seconds: remaining.unsigned_abs(),
            });
        }
        last.insert(id, now);
        Ok(())
    }

    async fn run(&self, actor: &Actor, id: SearchToolId) -> Result<ProbeReport, ProbeError> {
        let tool = self.tools.manageable(actor, id).await?;
        self.claim(id)?;
        let failed = |check| Ok(ProbeReport::Failed { check });
        let Some(port) = self
            .providers
            .get(&ProviderId(tool.provider.clone()))
            .and_then(|ports| ports.families.search.clone())
        else {
            return failed(ProbeCheck::Provider);
        };
        let Some(base_url) = api_base(&tool).or_else(|| port.default_base_url()) else {
            return failed(ProbeCheck::BaseUrl);
        };
        let row = deployment_of(&tool, base_url.clone());
        if row.endpoint.validate(tool.owner_org.is_none()).is_err() {
            return failed(ProbeCheck::BaseUrl);
        }
        let Ok(version) = price_version(&self.snapshot) else {
            return failed(ProbeCheck::Price);
        };
        if priced(&*self.prices, &tool, &version, 1, self.clock.now()).is_err() {
            return failed(ProbeCheck::Price);
        }
        if self.credentials.resolve(&row, None).await.is_err() {
            return failed(ProbeCheck::Credential);
        }
        Ok(ProbeReport::Ready {
            provider: tool.provider,
            base_host: base_url.host_str().unwrap_or_default().to_owned(),
        })
    }
}

impl<R: SearchToolRepo + 'static, G: IdGen + 'static> SearchToolProbes for SearchToolProbe<R, G> {
    async fn probe(&self, actor: &Actor, id: SearchToolId) -> Result<ProbeReport, ProbeError> {
        self.run(actor, id).await
    }
}
