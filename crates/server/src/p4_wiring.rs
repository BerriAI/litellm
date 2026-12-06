//! Assembly of the P4 endpoint families (plan Task 27): the managed resource deleters, the
//! services behind the file, batch, fine-tuning, video, run and media routes, the passthrough, the
//! asynchronous job poller, the leader jobs and recovery hooks of the stored Responses and of the
//! managed resources, and what shutdown stops.
//!
//! The services themselves are built by their tasks; this module only gives them what they run
//! on. Nothing here decides a rule: a provider call has the credentials of its deployment or none,
//! a client body is never forwarded to an upstream that holds the gateway's credential, and a
//! limit the file does not set stays the table's default.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use litellm_api_http::inbound::BodyLimitExemption;
use litellm_api_http::realtime::RealtimeEdge;
use litellm_api_http::{files, jobs, media, passthrough, resources};
use litellm_app::billing::ExpiredOpHook;
use litellm_app::billing::recovery_background::{BackgroundRecovery, CancelSweeper};
use litellm_app::config::SnapshotHandle;
use litellm_app::inference::{
    CallPipeline, ChatEndpoint, CompletionsEndpoint, CredentialResolver, EmbeddingsEndpoint,
    MediaUploads, OcrDocuments, PipelineServices, ResponsesEndpoint,
};
use litellm_app::jobs::DynJob;
use litellm_app::jobs::async_jobs::JobDrivers;
use litellm_app::jobs::batches::{BatchesConfig, BatchesEndpoint, BatchesService};
use litellm_app::jobs::executed_batch::{
    ExecutedBatchConfig, ExecutedBatchEndpoint, ExecutedBatchParts, ExecutedBatchRunner, LinePorts,
    ProviderOutput,
};
use litellm_app::jobs::fine_tuning::{FineTuningConfig, FineTuningEndpoint, FineTuningService};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_app::jobs::runs::{
    AssistantsRunsEndpoint, AssistantsRunsService, EvalRunsEndpoint, EvalRunsService,
    InteractionsBackground, InteractionsService,
};
use litellm_app::jobs::video::{VideoConfig, VideoEndpoint, VideoService};
use litellm_app::passthrough::{
    AnonymousThrottle, ConfigError, Hit, PassthroughConfig, PassthroughConfigService,
    PassthroughParts, PassthroughService, PassthroughSockets, RouteTable, SocketConfig,
    SocketParts,
};
use litellm_app::pricing::versions::{PriceBook, StoredPriceBook};
use litellm_app::resources::files::{FilesConfig, FilesEndpoint, FilesService};
use litellm_app::resources::misc::{self, MiscConfig, UpstreamAccess};
use litellm_app::resources::storage_meter::{
    StorageMeter, StoragePrices, StoragePricing, StorageSizes,
};
use litellm_app::resources::vector_store_api;
use litellm_app::resources::vector_stores::{FileCopier, VectorStoreUpstream};
use litellm_app::resources::{
    BindingSealer, Deleters, ManagedResourceReconcile, ManagedResourceService,
};
use litellm_app::responses::ResponseStore;
use litellm_app::responses::background::{BackgroundRegistry, listen_for_cancels};
use litellm_app::responses::cleanup::{DEFAULT_CLEANUP_BATCH, ResponsesCleanup};
use litellm_app::secrets::shred::DekCryptoShred;
use litellm_app::session::{AuditSink, SessionConfig};
use litellm_app::uploads::BodyLimits;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::price::{Adjustments, Price, Prices, When};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::InstanceId;
use litellm_domain::money::UnitPrice;
use litellm_domain::passthrough::provider;
use litellm_domain::passthrough::route::{HttpMethod, PassthroughRoute, RouteError};
use litellm_domain::router::Timeouts;
use litellm_domain::usage::StorageKind;
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_infra_http::passthrough::HttpPassthroughUpstream;
use litellm_infra_http::passthrough_socket::HttpPassthroughSocket;
use litellm_infra_http::{
    ClientTimeouts, HttpClients, HttpDocumentFetcher, HttpError, SystemResolver,
};
use litellm_infra_postgres::admin_pricing::PgPricingAdminRepo;
use litellm_infra_postgres::async_jobs::PgAsyncJobRepo;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_infra_postgres::passthrough::PgPassthroughRepo;
use litellm_infra_postgres::pool_auth::PgCredential;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::resources::PgResourceRepo;
use litellm_infra_postgres::responses::{PgCancelSubscription, PgResponseRepo};
use litellm_infra_postgres::team_deks::PgDekShredRepo;
use litellm_infra_redis::RedisLimiter;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_ports::async_jobs::{AsyncJobRepo, JobMetrics};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::passthrough::PassthroughCredentials;
use litellm_ports::resources::ResourceRepo;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::config::BootstrapConfig;

/// The most a provider management call may take, retries included.
const MANAGEMENT_BUDGET: Duration = Duration::from_secs(120);
/// The pause before a lost cancel subscription is opened again.
const CANCEL_RESUBSCRIBE_DELAY: Duration = Duration::from_secs(1);
/// Names the dedicated connection that listens for the cancellation of background Responses.
const CANCEL_APPLICATION: &str = "litellm_cancel";
/// Teams a crypto-shred pass reads per page.
const DEK_SHRED_BATCH: u32 = 100;

/// Why the P4 services cannot be assembled.
#[derive(Debug, thiserror::Error)]
pub(crate) enum WiringError {
    #[error(transparent)]
    Http(#[from] HttpError),
    #[error(transparent)]
    Route(#[from] RouteError),
}

/// The deleters of the managed resource kinds and the files endpoint they and the files service
/// share.
pub(crate) struct Families {
    pub(crate) files: Arc<FilesEndpoint>,
    pub(crate) deleters: Deleters,
}

/// The provider side of the families: which adapter serves a deployment and with whose
/// credentials. A credential resolves per deployment and never falls back to the host's.
pub(crate) fn families(
    limits: &BodyLimits,
    registry: &Arc<litellm_ports::provider::ProviderRegistry>,
    credentials: &Arc<dyn CredentialResolver>,
) -> Families {
    let files_cfg = files_config(limits);
    let files = Arc::new(FilesEndpoint::new(
        Arc::clone(registry),
        Arc::clone(credentials),
        files_cfg.provider_timeouts,
        files_cfg.provider_budget,
    ));
    let access = Arc::new(UpstreamAccess::new(
        Arc::clone(registry),
        Arc::clone(credentials),
        &MiscConfig::default(),
    ));
    let vector_stores = Arc::new(VectorStoreUpstream::new(
        Arc::clone(registry),
        Arc::clone(credentials),
        Timeouts::default(),
    ));
    let deleters = vector_store_api::deleters(
        misc::deleters(Deleters::default().with(Arc::clone(&files)), &access),
        &vector_stores,
    );
    Families { files, deleters }
}

fn files_config(limits: &BodyLimits) -> FilesConfig {
    FilesConfig {
        limits: limits.clone(),
        ..FilesConfig::default()
    }
}

/// The hooks recovery calls for an operation it moved: the stored Responses that hang on it.
pub(crate) fn recovery_hooks(
    store: &Arc<dyn ResponseStore>,
    cfg: &BootstrapConfig,
) -> Vec<Arc<dyn ExpiredOpHook>> {
    vec![Arc::new(BackgroundRecovery::new(
        Arc::clone(store),
        &cfg.responses.responses_config().background,
    ))]
}

/// The leader jobs of the families: the cleanup of stored Responses, the daily storage meter and
/// the deferred crypto-shred of deleted teams.
pub(crate) fn leader_jobs(
    cfg: &BootstrapConfig,
    pools: &PgPools,
    billing: &PgBillingRepo,
    snapshot: &SnapshotHandle,
) -> Vec<Box<dyn DynJob>> {
    let cleanup = ResponsesCleanup {
        repo: PgResponseRepo::new(pools),
        clock: SystemClock,
        batch: DEFAULT_CLEANUP_BATCH,
        item_grace: cfg.responses.item_grace(),
    };
    let meter = StorageMeter::new(
        billing.clone(),
        Arc::new(PgResourceRepo::new(pools)),
        Arc::new(RecordedSizes),
        Arc::new(FlatStoragePrice {
            snapshot: snapshot.clone(),
            vector_store_gb_day: cfg.resources.vector_store_gb_day_price(),
        }),
        snapshot.clone(),
        SystemClock,
    );
    let shred = DekCryptoShred {
        repo: PgDekShredRepo::new(pools),
        batch: DEK_SHRED_BATCH,
    };
    vec![Box::new(cleanup), Box::new(meter), Box::new(shred)]
}

/// The size of a stored resource as the gateway recorded it. The provider's own report of a
/// vector store's size is not read: no public read of it exists in `app::resources`.
struct RecordedSizes;

impl StorageSizes for RecordedSizes {
    fn reported<'a>(
        &'a self,
        _: &'a litellm_ports::resources::ResourceRow,
    ) -> futures_util::future::BoxFuture<'a, Option<u64>> {
        Box::pin(std::future::ready(None))
    }
}

/// The operator's flat price of a GB-day of vector store storage under the active price version.
struct FlatStoragePrice {
    snapshot: SnapshotHandle,
    vector_store_gb_day: Option<Decimal>,
}

impl StoragePrices for FlatStoragePrice {
    fn of(&self, kind: StorageKind) -> Option<StoragePricing> {
        let rate = match kind {
            StorageKind::VectorStore => self.vector_store_gb_day?,
            _ => return None,
        };
        let snapshot = self.snapshot.load();
        let version = PriceVersion {
            catalog: snapshot.global.active_catalog.as_ref()?.id,
            overrides: OverridesRevision(snapshot.global.overrides_revision),
        };
        Some(StoragePricing {
            prices: Prices::new(
                BTreeMap::from([(
                    Price::online(Meter::Storage(kind), When::default()),
                    UnitPrice::new(rate).ok()?,
                )]),
                None,
                Default::default(),
                None,
            ),
            adjustments: Adjustments::default(),
            version,
        })
    }
}

/// The paths the gateway itself serves, so that a configured passthrough endpoint at one of them
/// never answers instead of the route (design §8.18.9 rule 1). A path with a parameter cannot be
/// named; the routes below a built-in wildcard are the operator's to override (rule 2).
pub(crate) fn builtin_routes() -> Result<Vec<PassthroughRoute>, RouteError> {
    const PREFIXES: [&str; 3] = ["/v1", "", "/openai/v1"];
    const COLLECTIONS: [&str; 30] = [
        "/chat/completions",
        "/completions",
        "/messages",
        "/messages/count_tokens",
        "/embeddings",
        "/responses",
        "/responses/compact",
        "/responses/input_tokens",
        "/realtime",
        "/files",
        "/batches",
        "/fine_tuning/jobs",
        "/videos",
        "/images/generations",
        "/images/edits",
        "/images/variations",
        "/audio/speech",
        "/audio/transcriptions",
        "/audio/translations",
        "/moderations",
        "/rerank",
        "/assistants",
        "/threads",
        "/containers",
        "/evals",
        "/skills",
        "/vector_stores",
        "/indexes",
        "/models",
        "/ocr",
    ];
    const FIXED: [&str; 15] = [
        "/v2/rerank",
        "/embeddings",
        "/utils/model_info",
        "/v1/utils/supported_params",
        "/v1/utils/token_counter",
        "/v1/utils/tokenize",
        "/v1/utils/detokenize",
        "/v1/utils/cost",
        "/v1/utils/transform_request",
        "/api/event_logging/batch",
        "/vertex_ai/live",
        "/health/live",
        "/health/ready",
        "/health/backlog",
        "/health/drain",
    ];
    let fixed: Vec<PassthroughRoute> = PREFIXES
        .into_iter()
        .flat_map(|prefix| COLLECTIONS.map(|path| format!("{prefix}{path}")))
        .chain(FIXED.map(str::to_owned))
        .map(|path| PassthroughRoute::builtin(&path, &HttpMethod::DEFAULT, false))
        .collect::<Result<_, _>>()?;
    Ok(fixed.into_iter().chain(provider::routes()?).collect())
}

/// What the surface of the families is assembled from.
pub(crate) struct SurfaceParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) limits: BodyLimits,
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) billing: PgBillingRepo,
    pub(crate) limiter: Arc<RedisLimiter>,
    pub(crate) sealer: Arc<dyn BindingSealer>,
    pub(crate) credentials: Arc<dyn PassthroughCredentials>,
    pub(crate) files: Arc<FilesEndpoint>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) instance: InstanceId,
    pub(crate) listen_url: SecretValue,
}

/// What the management routes that run as a store's owner are built from.
pub(crate) struct OwnerRouteParts<'a> {
    pub(crate) identity: &'a crate::identity_wiring::Identity,
    pub(crate) pools: &'a PgPools,
    /// Where the owner's seat is taken from.
    pub(crate) seats: Arc<dyn litellm_app::auth::OwnerSeats>,
}

/// A function that mounts a service on the routes of a router.
type RouteMount = Arc<dyn Fn(Router) -> Router + Send + Sync>;

/// The services of the families' routes, the passthrough and the loops that run beside them.
pub(crate) struct Surface {
    files: Arc<FilesService>,
    file_copier: Arc<dyn FileCopier>,
    uploads: Arc<MediaUploads>,
    documents: Arc<OcrDocuments>,
    /// Mounts the RAG ingest service on the routes of a router.
    rag_ingest: RouteMount,
    /// Builds the management routes that ingest into and search a store as its owner.
    vector_store_owner: Arc<dyn for<'a> Fn(OwnerRouteParts<'a>) -> Router + Send + Sync>,
    batches: Arc<BatchesService>,
    fine_tuning: Arc<FineTuningService>,
    video: Arc<VideoService>,
    evals: Arc<EvalRunsService>,
    assistants: Arc<AssistantsRunsService>,
    interactions: Arc<InteractionsService>,
    passthrough: Arc<PassthroughService>,
    sockets: Arc<PassthroughSockets>,
    routes: Arc<PassthroughConfigService>,
    table: Arc<RouteTable>,
    poller: Arc<AsyncJobPoller>,
    runner: Arc<ExecutedBatchRunner>,
    resources: Arc<ManagedResourceService>,
    responses: Arc<dyn ResponseStore>,
    registry: Arc<BackgroundRegistry>,
    cfg: ShutdownCfg,
    route_reload: Duration,
    listen_url: SecretValue,
    /// How the cancel `LISTEN` session authenticates: as the pools do.
    listen_credential: PgCredential,
    instance: InstanceId,
}

/// What the loops of the surface are configured with.
#[derive(Clone, Copy)]
struct ShutdownCfg {
    background: litellm_app::responses::background::BackgroundConfig,
}

/// What shutdown stops besides the pipeline's own tasks.
pub(crate) struct Draining {
    pub(crate) registry: Arc<BackgroundRegistry>,
    pub(crate) batch_runs: TaskTracker,
}

/// Assembles the surface over the pipeline services `svc`.
pub(crate) fn surface<A>(
    svc: &Arc<PipelineServices<A>>,
    parts: SurfaceParts<'_>,
) -> Result<Surface, WiringError>
where
    A: litellm_app::identity::api_auth::ApiAuthentication + 'static,
{
    let SurfaceParts {
        cfg,
        limits,
        pools,
        http,
        billing,
        limiter,
        sealer,
        credentials,
        files,
        metrics,
        instance,
        listen_url,
    } = parts;
    let clock: Arc<dyn Clock> = Arc::clone(&svc.clock);
    let ids: Arc<dyn IdGen> = Arc::clone(&svc.ids);
    let timeouts = Timeouts::default();
    let parser = Arc::new(MultipartUploadParser);
    let resource_repo = Arc::new(PgResourceRepo::new(pools));
    let job_repo = Arc::new(PgAsyncJobRepo::new(pools));

    let file_copier: Arc<dyn FileCopier> = files.clone();
    let files_service = Arc::new(FilesService::new(
        Arc::clone(&svc.resources),
        files,
        parser.clone(),
        svc.snapshot.clone(),
        Arc::clone(&clock),
        files_config(&limits),
    ));
    let uploads = Arc::new(MediaUploads::new(parser.clone(), limits.clone()));
    let documents = Arc::new(OcrDocuments::new(Arc::new(HttpDocumentFetcher::new(
        Arc::new(http.clone()),
        cfg.http.client_url_policy(),
    ))));
    let (rag_ingest, ingest) = rag_ingest_mount(
        svc,
        (Arc::clone(&files_service), Arc::clone(&file_copier)),
        (parser.clone(), limits.clone()),
        (cfg, http),
    );
    let vector_store_owner = vector_store_owner_routes(
        svc,
        ingest,
        Arc::clone(&file_copier),
        (Arc::clone(&clock), Arc::clone(&ids)),
    );

    let batches_endpoint = Arc::new(BatchesEndpoint::new(
        Arc::clone(&svc.providers),
        timeouts,
        MANAGEMENT_BUDGET,
    ));
    let fine_tuning_endpoint = Arc::new(FineTuningEndpoint::new(
        Arc::clone(&svc.providers),
        timeouts,
        MANAGEMENT_BUDGET,
    ));
    let video_endpoint = Arc::new(VideoEndpoint::new(
        Arc::clone(&svc.providers),
        timeouts,
        MANAGEMENT_BUDGET,
    ));
    let eval_endpoint = Arc::new(EvalRunsEndpoint::new(
        Arc::clone(&svc.providers),
        timeouts,
        MANAGEMENT_BUDGET,
    ));
    let assistants_endpoint = Arc::new(AssistantsRunsEndpoint::new(
        Arc::clone(&svc.providers),
        timeouts,
        MANAGEMENT_BUDGET,
    ));
    let interactions_endpoint = Arc::new(InteractionsBackground::new(
        Arc::clone(&svc.providers),
        timeouts,
        MANAGEMENT_BUDGET,
    ));

    let runner = Arc::new(ExecutedBatchRunner::new(
        ExecutedBatchParts {
            ports: LinePorts {
                chat: Arc::new(CallPipeline::<ChatEndpoint, A>::new(Arc::clone(svc))),
                completions: Arc::new(CallPipeline::<CompletionsEndpoint, A>::new(Arc::clone(svc))),
                embeddings: Arc::new(CallPipeline::<EmbeddingsEndpoint, A>::new(Arc::clone(svc))),
                responses: Arc::new(CallPipeline::<ResponsesEndpoint, A>::new(Arc::clone(svc))),
            },
            admission: Arc::clone(&svc.admission),
            jobs: Arc::clone(&svc.jobs),
            endpoint: Arc::new(ExecutedBatchEndpoint),
            input: files_service.clone(),
            output: Arc::new(ProviderOutput::new(
                Arc::clone(&svc.providers),
                Arc::clone(&svc.credentials),
                timeouts,
                MANAGEMENT_BUDGET,
            )),
            repo: Arc::clone(&job_repo) as Arc<dyn AsyncJobRepo>,
            resources: Arc::clone(&resource_repo) as Arc<dyn ResourceRepo>,
            snapshot: svc.snapshot.clone(),
            clock: Arc::clone(&clock),
        },
        ExecutedBatchConfig::default(),
    ));

    let batches = Arc::new(
        BatchesService::new(
            Arc::clone(&svc.jobs),
            Arc::clone(&batches_endpoint),
            Arc::clone(&svc.resources),
            Arc::clone(&resource_repo) as Arc<dyn ResourceRepo>,
            svc.snapshot.clone(),
            Arc::clone(&clock),
            BatchesConfig::default(),
        )
        .with_executed(Arc::clone(&runner)),
    );
    let fine_tuning = Arc::new(FineTuningService::new(
        Arc::clone(&svc.jobs),
        Arc::clone(&fine_tuning_endpoint),
        Arc::clone(&svc.resources),
        svc.snapshot.clone(),
        Arc::clone(&clock),
        FineTuningConfig::default(),
    ));
    let video = Arc::new(VideoService::new(
        Arc::clone(&svc.jobs),
        Arc::clone(&video_endpoint),
        Arc::clone(&svc.resources),
        svc.snapshot.clone(),
        Arc::clone(&clock),
        parser,
        limits.clone(),
        VideoConfig::default(),
    ));
    let evals = Arc::new(EvalRunsService::new(
        Arc::clone(&svc.jobs),
        Arc::clone(&eval_endpoint),
        Arc::clone(&svc.resources),
        svc.snapshot.clone(),
        Arc::clone(&clock),
    ));
    let prices: Arc<dyn PriceBook> = Arc::new(StoredPriceBook::new(
        PgCatalogStore::new(pools, Arc::new(UlidGen)),
        PgPricingAdminRepo::new(pools),
    ));
    let assistants = Arc::new(AssistantsRunsService::new(
        Arc::clone(&svc.jobs),
        Arc::clone(&assistants_endpoint),
        Arc::clone(&svc.resources),
        svc.snapshot.clone(),
        Arc::clone(&prices),
        Arc::clone(&clock),
    ));
    let interactions = Arc::new(InteractionsService::new(
        Arc::clone(&svc.jobs),
        Arc::clone(&interactions_endpoint),
        Arc::clone(&svc.resources),
        svc.snapshot.clone(),
        Arc::clone(&clock),
    ));

    let jobs_cfg = cfg.jobs.jobs_config();
    let drivers = JobDrivers::default()
        .with(batches_endpoint)
        .with(runner.endpoint())
        .with(fine_tuning_endpoint)
        .with(video_endpoint)
        .with(eval_endpoint)
        .with(assistants_endpoint)
        .with(interactions_endpoint);
    let poller = Arc::new(AsyncJobPoller::new(
        PollerParts {
            repo: job_repo as Arc<dyn AsyncJobRepo>,
            ledger: Arc::new(billing),
            drivers,
            snapshot: svc.snapshot.clone(),
            prices,
            credentials: Arc::clone(&svc.credentials),
            sealer,
            instance,
            clock: Arc::clone(&clock),
            ids: Arc::clone(&ids),
            metrics: metrics as Arc<dyn JobMetrics>,
            audit: Arc::new(PgAuditSink::new(pools)),
            ops: Arc::new(PgOpsAlertWriter::new(pools, Arc::clone(&clock))),
        },
        jobs_cfg,
    ));

    let table = Arc::new(RouteTable::new(
        builtin_routes()?,
        cfg.passthrough.builtin_routes_first(),
    ));
    let passthrough_repo = Arc::new(PgPassthroughRepo::new(pools));
    let default_body_limit = usize::try_from(
        limits
            .resolve(litellm_app::uploads::UploadRoute::Passthrough, None)
            .file_bytes,
    )
    .unwrap_or(usize::MAX);
    let routes = Arc::new(PassthroughConfigService::new(
        passthrough_repo.clone(),
        Arc::clone(&table),
        Arc::clone(&ids),
        default_body_limit,
    ));
    let passthrough_service = Arc::new(PassthroughService::new(PassthroughParts {
        jobs: Some(Arc::clone(&svc.jobs)),
        repo: passthrough_repo,
        upstream: Arc::new(HttpPassthroughUpstream::new(
            http.clone(),
            cfg.http.global_url_policy(),
            ClientTimeouts {
                connect: cfg.http.connect_timeout(),
                total: Some(cfg.http.request_timeout()),
            },
        )),
        credentials,
        admission: Arc::clone(&svc.admission),
        resources: Arc::clone(&svc.resources),
        snapshot: svc.snapshot.clone(),
        clock: Arc::clone(&clock),
        ids,
        gate: Arc::new(AnonymousThrottle::new(
            limiter,
            cfg.passthrough.anonymous_per_minute(),
        )),
        table: Arc::clone(&table),
        tasks: svc.tasks.clone(),
        cfg: PassthroughConfig {
            default_body_limit,
            builtin_routes_first: cfg.passthrough.builtin_routes_first(),
            acl_cache_ttl: cfg.passthrough.acl_cache_ttl(),
            settle_retries: svc.cfg.settle_retries,
        },
    }));
    let sockets = Arc::new(PassthroughSockets::new(SocketParts {
        service: Arc::clone(&passthrough_service),
        upstream: Arc::new(HttpPassthroughSocket::new(
            Arc::new(SystemResolver),
            cfg.http.global_url_policy(),
            cfg.http.connect_timeout(),
            cfg.http.proxy_required(),
        )?),
        audit: Arc::new(PgAuditSink::new(pools)),
        cfg: SocketConfig {
            limits: cfg.realtime.session_limits(),
            max_message_bytes: usize::try_from(limits.ws_frame_bytes).unwrap_or(usize::MAX),
            ..SocketConfig::default()
        },
    }));

    Ok(Surface {
        files: files_service,
        file_copier,
        uploads,
        documents,
        rag_ingest,
        vector_store_owner,
        batches,
        fine_tuning,
        video,
        evals,
        assistants,
        interactions,
        passthrough: passthrough_service,
        sockets,
        routes,
        table,
        poller,
        runner,
        resources: Arc::clone(&svc.resources),
        responses: Arc::clone(&svc.responses.store),
        registry: Arc::clone(&svc.responses.registry),
        cfg: ShutdownCfg {
            background: cfg.responses.responses_config().background,
        },
        route_reload: cfg.passthrough.route_reload_interval(),
        listen_url,
        listen_credential: pools.credential().clone(),
        instance,
    })
}

/// The RAG ingest service over the files service of the surface and the PDF extractor the `[rag]`
/// section configures (in a worker process when `pdf_worker_path` names one), as the function that
/// mounts it and the service itself.
fn rag_ingest_mount<A>(
    svc: &Arc<PipelineServices<A>>,
    (files, copier): (Arc<FilesService>, Arc<dyn FileCopier>),
    (parser, limits): (Arc<MultipartUploadParser>, BodyLimits),
    (cfg, http): (&BootstrapConfig, &HttpClients),
) -> (RouteMount, Arc<litellm_app::inference::rag::RagIngest<A>>)
where
    A: litellm_app::identity::api_auth::ApiAuthentication + 'static,
{
    let extractor = litellm_infra_documents::PdfTextExtractor::new(
        cfg.rag.pdf_max_concurrent,
        cfg.rag.pdf_max_concurrent_per_org,
    );
    let extractor = match &cfg.rag.pdf_worker_path {
        Some(program) => extractor.with_worker(litellm_infra_documents::PdfWorker {
            program: program.clone(),
            args: Vec::new(),
            memory_limit_kib: cfg.rag.pdf_worker_memory_mib.saturating_mul(1024),
            cpu_seconds: cfg.rag.pdf_worker_cpu_seconds,
            sandbox: cfg.rag.pdf_worker_sandbox(),
        }),
        None => extractor,
    };
    let extractor: Arc<dyn litellm_ports::documents::PdfExtractor> = Arc::new(extractor);
    let fetcher: Arc<dyn litellm_ports::media::DocumentFetcher> = Arc::new(
        HttpDocumentFetcher::new(Arc::new(http.clone()), cfg.http.client_url_policy()),
    );
    let parser: Arc<dyn litellm_ports::upload::UploadParser> = parser;
    let ingest = Arc::new(litellm_app::inference::rag::RagIngest::new(
        Arc::clone(svc),
        (files, Some(copier)),
        (extractor, fetcher),
        (parser, limits),
        cfg.rag.ingest_limits(),
    ));
    let mounted = Arc::clone(&ingest);
    (
        Arc::new(move |router| litellm_api_http::rag::attach(router, Arc::clone(&mounted))),
        ingest,
    )
}

/// The management routes that ingest into and search a managed vector store as its owner: the
/// vector store use cases and the RAG ingest of the data plane, run on the owner's seat.
fn vector_store_owner_routes<A>(
    svc: &Arc<PipelineServices<A>>,
    ingest: Arc<litellm_app::inference::rag::RagIngest<A>>,
    copier: Arc<dyn FileCopier>,
    (clock, ids): (Arc<dyn Clock>, Arc<dyn IdGen>),
) -> Arc<dyn for<'a> Fn(OwnerRouteParts<'a>) -> Router + Send + Sync>
where
    A: litellm_app::identity::api_auth::ApiAuthentication + 'static,
{
    let svc = Arc::clone(svc);
    Arc::new(move |parts: OwnerRouteParts<'_>| {
        let OwnerRouteParts {
            identity,
            pools,
            seats,
        } = parts;
        let audit: Arc<dyn litellm_ports::audit::AuditSink> = Arc::new(PgAuditSink::new(pools));
        litellm_api_http::admin::vector_stores::owner_router(
            identity.admin_auth(),
            Arc::new(
                litellm_app::resources::vector_store_admin::VectorStoreOwnerCalls::new(
                    Arc::clone(&svc.resources),
                    Arc::new(
                        litellm_app::resources::vector_store_admin::PipelineOwnerCalls::new(
                            Arc::new(vector_store_api::VectorStoreResources::over(
                                Arc::clone(&svc),
                                Some(Arc::clone(&copier)),
                            )),
                            Arc::clone(&ingest),
                        ),
                    ),
                    seats,
                    (audit, Arc::clone(&clock), Arc::clone(&ids)),
                    svc.tasks.clone(),
                ),
            ),
            identity.edge(),
        )
    })
}

impl Surface {
    /// Loads the configured passthrough endpoints into the route table; routes are served only
    /// from what was read.
    pub(crate) async fn load_routes(&self) -> Result<(), ConfigError> {
        self.routes.reload().await
    }

    /// Mounts the services on the routes of `router`.
    pub(crate) fn attach(&self, router: Router) -> Router {
        let router = files::attach(router, Arc::clone(&self.files));
        let router = (self.rag_ingest)(router);
        let router = resources::attach_file_copier(router, Arc::clone(&self.file_copier));
        let router = media::attach(
            router,
            Arc::clone(&self.uploads),
            Arc::clone(&self.documents),
        );
        let router = jobs::attach(router, Arc::clone(&self.batches));
        let router = jobs::attach_services(
            router,
            Arc::clone(&self.fine_tuning),
            Arc::clone(&self.video),
        );
        let router = jobs::attach_runs(
            router,
            Arc::clone(&self.evals),
            Arc::clone(&self.assistants),
            Arc::clone(&self.interactions),
        );
        let router = passthrough::attach(router, Arc::clone(&self.passthrough));
        passthrough::attach_sockets(router, Arc::clone(&self.sockets))
    }

    /// The management routes that ingest into and search a managed vector store as its owner.
    pub(crate) fn vector_store_owner_routes(&self, parts: OwnerRouteParts<'_>) -> Router {
        (self.vector_store_owner)(parts)
    }

    /// The requests whose body the inbound limit leaves to their handler: multipart uploads and
    /// the requests a passthrough endpoint serves under its own limit.
    pub(crate) fn exemption(&self) -> BodyLimitExemption {
        let table = Arc::clone(&self.table);
        BodyLimitExemption::uploads_and(move |parts| {
            let Ok(method) = parts.method.as_str().parse::<HttpMethod>() else {
                return false;
            };
            let path = parts.uri.path();
            table.org_candidate(method, path)
                || matches!(
                    table.lookup(method, path, litellm_app::passthrough::Audience::Global),
                    Hit::Endpoint(_)
                )
        })
    }

    /// What shutdown has to stop.
    pub(crate) fn draining(&self) -> Draining {
        Draining {
            registry: Arc::clone(&self.registry),
            batch_runs: self.runner.tasks().clone(),
        }
    }

    /// Starts the loops every instance that admits requests runs by itself: the job poller, the
    /// compensation of managed resources, the sweep of unanswered cancel requests, the listener
    /// of cancels announced by other instances and the reload of the route table.
    pub(crate) fn spawn(&self, stop: &CancellationToken, set: &mut JoinSet<()>) {
        let poller = Arc::clone(&self.poller);
        let poll_stop = stop.clone();
        set.spawn(async move { poller.run(poll_stop).await });
        set.spawn(ManagedResourceReconcile::run(
            Arc::clone(&self.resources),
            stop.clone(),
        ));
        set.spawn(
            CancelSweeper::new(Arc::clone(&self.responses), self.cfg.background).run(stop.clone()),
        );
        set.spawn(follow_cancels(
            self.listen_url.clone(),
            self.listen_credential.clone(),
            format!("{CANCEL_APPLICATION}_{}", self.instance),
            Arc::clone(&self.registry),
            stop.clone(),
        ));
        set.spawn(reload_routes(
            Arc::clone(&self.routes),
            self.route_reload,
            stop.clone(),
        ));
    }
}

/// Listens for the cancellation of background Responses until `stop`, opening the subscription
/// again after a loss.
async fn follow_cancels(
    url: SecretValue,
    credential: PgCredential,
    application: String,
    registry: Arc<BackgroundRegistry>,
    stop: CancellationToken,
) {
    while !stop.is_cancelled() {
        match PgCancelSubscription::connect(&url, &credential, &application).await {
            Ok(subscription) => listen_for_cancels(subscription, &registry, stop.clone()).await,
            Err(error) => tracing::warn!(event = "background_cancel_subscribe_failed", %error),
        }
        tokio::select! {
            () = stop.cancelled() => return,
            () = tokio::time::sleep(CANCEL_RESUBSCRIBE_DELAY) => {}
        }
    }
}

/// Rereads the passthrough registry every `every`: a write by another instance
/// reaches this one within it.
async fn reload_routes(
    routes: Arc<PassthroughConfigService>,
    every: Duration,
    stop: CancellationToken,
) {
    let mut ticker = tokio::time::interval(every);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticker.tick() => {}
        }
        if let Err(error) = routes.reload().await {
            tracing::warn!(event = "passthrough_routes_reload_failed", %error);
        }
    }
}

/// The WebSocket edge with the limits of `[realtime]`, `[responses]` and `[uploads]`.
pub(crate) fn realtime_edge(
    cfg: &BootstrapConfig,
    limits: &BodyLimits,
    audit: Arc<dyn AuditSink>,
    transcription: Arc<dyn litellm_app::session::TranscriptionCheck>,
) -> RealtimeEdge {
    RealtimeEdge {
        session: SessionConfig {
            limits: cfg.realtime.session_limits(),
            ..SessionConfig::default()
        },
        responses: cfg.responses.ws_responses(),
        transcription,
        max_frame_bytes: usize::try_from(limits.ws_frame_bytes).unwrap_or(usize::MAX),
        ..RealtimeEdge::new(audit)
    }
}
