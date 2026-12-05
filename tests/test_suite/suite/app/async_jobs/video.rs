//! Video jobs over the real ledger, PostgreSQL, Redis and the team data key (plan P4 Task 19;
//! design §8.18.3 D, `failed_job_billing`).
//!
//! D2 exception (plan Global Constraints): the provider side is the typed `VideoProvider` stub
//! `StubVideo`. It answers what the case scripts and imitates no provider's bytes. Creation,
//! admission, the poller, settlement, ownership and the upload parser run for real.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt, stream};
use http::{HeaderMap, HeaderValue, header};
use litellm_app::UlidGen;
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::jobs::async_jobs::{JobDrivers, JobsConfig};
use litellm_app::jobs::poll::{AsyncJobPoller, PollerParts};
use litellm_app::jobs::video::{VideoConfig, VideoEndpoint, VideoService};
use litellm_app::uploads::{BodyError, BodyLimits, BodyStream};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{DeploymentId, InstanceId, RequestId};
use litellm_domain::jobs::JobTerminal;
use litellm_domain::limits::{Budget, BudgetPeriod};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Quantity;
use litellm_domain::router::Timeouts;
use litellm_domain::router::policy::{DeploymentParams, FailedJobBilling};
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::usage::{ServiceUnit, Usage, VideoResolution};
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::async_jobs::{AsyncJobRepo, JobMetrics};
use litellm_ports::provider::{
    Call, CancelAck, Capabilities, DeploymentView, FamilyPorts, JobPoll, ParamMatrix, ProtocolSet,
    Provider, ProviderFuture, ProviderId, ProviderJobRef, ProviderPorts, ProviderRegistry,
    ResolvedCredentials, UpstreamError, VideoProvider, VideoRequest,
};
use litellm_protocol::video;
use litellm_test_suite::stubs::StubBound;
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

use super::{Recorder, StubJobs, World, money};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::rig::{Rig, STUB_RESPONSES, closed_base};
use crate::support::bounded;

const PROVIDER_JOB: &str = "video_PROVIDER_REF";
const PROVIDER_CHARACTER: &str = "char_PROVIDER_REF";
const MODEL: &str = "video-model";
const UPSTREAM: &str = "sora-2";

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn seconds_usage(seconds: u64) -> Usage {
    Usage {
        service: BTreeMap::from([(
            ServiceUnit::VideoOutSeconds {
                resolution: VideoResolution::new("720p"),
            },
            Quantity::from_u64(seconds),
        )]),
        ..Usage::estimated()
    }
}

struct StubVideo {
    submitted: Mutex<Vec<(VideoRequest, DeploymentId)>>,
    polls: Mutex<VecDeque<JobTerminal>>,
    usage: Mutex<Usage>,
    finalizes: AtomicUsize,
    character_reads: AtomicUsize,
}

impl StubVideo {
    fn new() -> Arc<StubVideo> {
        Arc::new(StubVideo {
            submitted: Mutex::new(Vec::new()),
            polls: Mutex::new(VecDeque::new()),
            usage: Mutex::new(seconds_usage(2)),
            finalizes: AtomicUsize::new(0),
            character_reads: AtomicUsize::new(0),
        })
    }

    fn ports(self: &Arc<StubVideo>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                video: Some(Arc::clone(self) as Arc<dyn VideoProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::new(StubBound { id: STUB_RESPONSES }),
        }
    }
}

impl Provider for StubVideo {
    fn id(&self) -> ProviderId {
        ProviderId(STUB_RESPONSES.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: Default::default(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

fn clip(status: &str) -> video::Video {
    video::Video {
        id: PROVIDER_JOB.to_owned(),
        status: status.to_owned(),
        object: None,
        model: None,
        size: None,
        seconds: None,
        progress: None,
        completed_at: litellm_protocol::Nullable::Absent,
        extra: Default::default(),
    }
}

impl VideoProvider for StubVideo {
    fn submit<'a>(&'a self, call: Call<'a, VideoRequest>) -> ProviderFuture<'a, ProviderJobRef> {
        Box::pin(async move {
            locked(&self.submitted).push((call.request, call.deployment.row.id));
            Ok(ProviderJobRef::new(PROVIDER_JOB))
        })
    }

    fn poll<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, JobPoll<video::Video>> {
        Box::pin(async move {
            Ok(match locked(&self.polls).pop_front() {
                Some(terminal) => {
                    let label = match terminal {
                        JobTerminal::Completed => "completed",
                        JobTerminal::Failed => "failed",
                        JobTerminal::Cancelled | JobTerminal::Expired => "cancelled",
                    };
                    JobPoll::Terminal(clip(label), terminal)
                }
                None => JobPoll::Running(clip("in_progress")),
            })
        })
    }

    fn cancel<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, CancelAck> {
        Box::pin(std::future::ready(Ok(CancelAck::Accepted)))
    }

    fn finalize<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
        _: &'a video::Video,
    ) -> ProviderFuture<'a, Usage> {
        Box::pin(async move {
            self.finalizes.fetch_add(1, Ordering::SeqCst);
            Ok::<Usage, UpstreamError>(locked(&self.usage).clone())
        })
    }

    fn content_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, futures_util::stream::BoxStream<'static, Result<Bytes, UpstreamError>>>
    {
        Box::pin(std::future::ready(Ok(stream::iter(vec![
            Ok(Bytes::from_static(b"abc")),
            Ok(Bytes::from_static(b"def")),
        ])
        .boxed())))
    }

    fn character_on<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        _: &'a ProviderJobRef,
    ) -> ProviderFuture<'a, video::Character> {
        self.character_reads.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(Ok(video::Character {
            id: PROVIDER_CHARACTER.to_owned(),
            object: Some("character".to_owned()),
            created_at: 1,
            name: "hero".to_owned(),
            extra: Default::default(),
        })))
    }
}

struct Clips {
    w: World,
    stub: Arc<StubVideo>,
    service: VideoService,
}

async fn clips_world(case: &str, declared: Option<FailedJobBilling>) -> Clips {
    let budget = Budget {
        hard_limit: Some(money("100")),
        soft_limit: None,
        period: BudgetPeriod::Month,
    };
    let mut rig = Rig::open_full(
        case,
        Setup {
            key_policy: Some(policy(Some(budget), None)),
            ..Setup::default()
        },
        false,
        Vec::new(),
    )
    .await;
    let group = rig
        .group(MODEL, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    let params = DeploymentParams {
        failed_job_billing: declared,
        ..DeploymentParams::default()
    };
    let deployment = rig
        .deployment_with(group, STUB_RESPONSES, closed_base(), UPSTREAM, &params)
        .await;
    rig.publish().await;
    let stub = StubVideo::new();
    let registry = Arc::new(ProviderRegistry::new([stub.ports()]).unwrap());
    let endpoint = Arc::new(VideoEndpoint::new(
        registry,
        Timeouts::default(),
        Duration::from_secs(60),
    ));
    let service = VideoService::new(
        Arc::clone(&rig.svc.jobs),
        Arc::clone(&endpoint),
        Arc::clone(&rig.svc.resources),
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.svc.clock),
        Arc::new(MultipartUploadParser),
        BodyLimits::default(),
        VideoConfig::default(),
    );
    let metrics = Arc::new(Recorder::default());
    let poller = AsyncJobPoller::new(
        PollerParts {
            repo: Arc::clone(&rig.jobs_repo) as Arc<dyn AsyncJobRepo>,
            ledger: Arc::new(rig.stack.repo.clone()),
            drivers: JobDrivers::default().with(endpoint),
            snapshot: rig.svc.snapshot.clone(),
            prices: super::prices_of(&rig),
            credentials: Arc::clone(&rig.svc.credentials),
            sealer: Arc::clone(&rig.bindings_sealer),
            instance: InstanceId::new(Ulid::new()),
            clock: Arc::clone(&rig.svc.clock),
            ids: Arc::new(UlidGen),
            metrics: Arc::clone(&metrics) as Arc<dyn JobMetrics>,
            audit: super::audit_of(&rig),
            ops: super::ops_of(&rig),
        },
        JobsConfig::default(),
    );
    Clips {
        w: World {
            rig,
            group,
            deployment,
            stub: Arc::new(StubJobs::new()),
            metrics,
            poller,
        },
        stub,
        service,
    }
}

fn create_request(seconds: Option<&str>, size: Option<&str>) -> video::CreateRequest {
    serde_json::from_value(json!({
        "prompt": "a cat", "model": MODEL, "seconds": seconds, "size": size
    }))
    .unwrap()
}

impl Clips {
    async fn create(
        &self,
        p: &Principal,
        req: video::CreateRequest,
    ) -> Result<video::Video, AppError> {
        self.service
            .create(p, RequestId::from_ulid(Ulid::new()), req, None)
            .await
    }

    async fn made(&self, p: &Principal) -> String {
        self.create(p, create_request(Some("4"), Some("1280x720")))
            .await
            .unwrap()
            .id
    }

    async fn row(&self, id: &str) -> litellm_ports::async_jobs::AsyncJobRow {
        self.w.row(&ManagedId::parse(id).unwrap()).await
    }

    async fn end(&self, id: &str, terminal: JobTerminal) {
        locked(&self.stub.polls).push_back(terminal);
        self.w.due(&ManagedId::parse(id).unwrap()).await;
        self.w.pass().await;
    }

    async fn reserved(&self, id: &str) -> Decimal {
        sqlx::query_scalar!(
            r#"SELECT COALESCE(SUM(amount), 0) AS "amount!" FROM budget_reservations WHERE operation_id = $1"#,
            to_uuid(self.row(id).await.operation.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    async fn spend_events(&self, id: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE operation_id = $1"#,
            to_uuid(self.row(id).await.operation.ulid())
        )
        .fetch_one(&self.w.rig.stack.fx.h.pool)
        .await
        .unwrap()
    }

    fn submits(&self) -> usize {
        locked(&self.stub.submitted).len()
    }
}

#[tokio::test]
async fn video_failed_charged_settles_authoritative_at_creation_price() {
    bounded(async {
        let c = clips_world("video_charged", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        assert_eq!(c.reserved(&id).await, dec("0.4"));
        let op = c.row(&id).await.operation;
        c.end(&id, JobTerminal::Failed).await;
        assert_eq!(c.w.settled_amount(op).await, Some(dec("0.4")));
        assert_eq!(c.spend_events(&id).await, 1);
        assert_eq!(
            c.stub.finalizes.load(Ordering::SeqCst),
            0,
            "a failed job is charged what the creation recorded, the provider is not asked"
        );
        c.end(&id, JobTerminal::Failed).await;
        assert_eq!(c.w.settled_amount(op).await, Some(dec("0.4")));
        assert_eq!(c.spend_events(&id).await, 1, "a job is billed once");
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn video_failed_free_settles_proven_zero() {
    bounded(async {
        let c = clips_world("video_free", Some(FailedJobBilling::Free)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        let op = c.row(&id).await.operation;
        c.end(&id, JobTerminal::Failed).await;
        assert_eq!(c.w.settled_amount(op).await, Some(Decimal::ZERO));
        assert_eq!(c.w.op_state(op).await, "settled");
        assert_eq!(c.row(&id).await.state, AsyncJobState::Finished);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn video_deployment_without_declaration_is_a_config_error() {
    bounded(async {
        let c = clips_world("video_undeclared", None).await;
        let owner = c.w.owner().await;
        let error = c
            .create(&owner, create_request(Some("4"), None))
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::Internal(_)), "{error:?}");
        assert_eq!(c.submits(), 0, "nothing was dispatched");
        let jobs = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM async_jobs"#)
            .fetch_one(&c.w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(jobs, 0);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_declaration_removed_after_creation_leaves_a_failed_job_unsettled() {
    bounded(async {
        let mut c = clips_world("video_undeclared_later", Some(FailedJobBilling::Free)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        let op = c.row(&id).await.operation;
        sqlx::query!("UPDATE deployments SET params = params - 'failed_job_billing'")
            .execute(&c.w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        c.w.rig.publish().await;
        c.end(&id, JobTerminal::Failed).await;
        assert_eq!(c.row(&id).await.state, AsyncJobState::Finalizing);
        assert_eq!(
            c.w.settled_amount(op).await,
            None,
            "never billed zero by default"
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn video_bound_uses_the_configured_maximum_when_seconds_are_absent() {
    bounded(async {
        let c = clips_world("video_bound", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let four = c
            .create(&owner, create_request(Some("4"), Some("1280x720")))
            .await
            .unwrap();
        let none = c
            .create(&owner, create_request(None, Some("1280x720")))
            .await
            .unwrap();
        let unsized_ = c
            .create(&owner, create_request(Some("4"), None))
            .await
            .unwrap();
        assert_eq!(c.reserved(&four.id).await, dec("0.4"));
        assert_eq!(c.reserved(&none.id).await, dec("2.0"), "20 seconds at 0.1");
        assert_eq!(
            c.reserved(&unsized_.id).await,
            dec("0.4"),
            "no size is bounded by the dearest tier"
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn video_completed_settles_the_seconds_the_provider_reports() {
    bounded(async {
        let c = clips_world("video_completed", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        let op = c.row(&id).await.operation;
        c.end(&id, JobTerminal::Completed).await;
        assert_eq!(c.w.settled_amount(op).await, Some(dec("0.2")));
        assert_eq!(
            c.service.get(&owner, &id).await.unwrap().status,
            "completed"
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_completed_clip_without_reported_seconds_is_never_settled_at_zero() {
    bounded(async {
        let c = clips_world("video_no_seconds", Some(FailedJobBilling::Free)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        let op = c.row(&id).await.operation;
        *locked(&c.stub.usage) = Usage::estimated();
        c.end(&id, JobTerminal::Completed).await;
        assert_eq!(c.row(&id).await.state, AsyncJobState::Finalizing);
        assert_eq!(c.w.settled_amount(op).await, None);
        for terminal in [JobTerminal::Cancelled, JobTerminal::Expired] {
            let other = c.made(&owner).await;
            let other_op = c.row(&other).await.operation;
            c.end(&other, terminal).await;
            assert_eq!(c.w.settled_amount(other_op).await, None, "{terminal:?}");
        }
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn video_request_allow_list_refuses_everything_else() {
    bounded(async {
        let c = clips_world("video_allow_list", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let mut extra = create_request(Some("4"), None);
        extra.extra.insert("surprise".to_owned(), json!(1));
        let mut no_model = create_request(Some("4"), None);
        no_model.model = None;
        let cases = [
            ("unknown field", extra),
            ("no model", no_model),
            ("zero seconds", create_request(Some("0"), None)),
            ("text seconds", create_request(Some("abc"), None)),
            ("too many seconds", create_request(Some("21"), None)),
            ("size without x", create_request(Some("4"), Some("720p"))),
            (
                "size with a sign",
                create_request(Some("4"), Some("-1280x720")),
            ),
        ];
        for (name, req) in cases {
            let error = c.create(&owner, req).await.unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{name}: {error:?}"
            );
        }
        let missing = create_request(Some("4"), None);
        let mut unknown_model = missing;
        unknown_model.model = Some("no-such-model".to_owned());
        let error = c.create(&owner, unknown_model).await.unwrap_err();
        assert!(matches!(error, AppError::ModelNotFound), "{error:?}");
        assert_eq!(c.submits(), 0);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn remix_edit_and_extension_run_where_the_source_lives_with_its_own_id() {
    bounded(async {
        let mut c = clips_world("video_derived", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let params = DeploymentParams {
            failed_job_billing: Some(FailedJobBilling::Charged),
            ..DeploymentParams::default()
        };
        let second =
            c.w.rig
                .deployment_with(c.w.group, STUB_RESPONSES, closed_base(), UPSTREAM, &params)
                .await;
        c.w.rig.publish().await;
        let id = c.made(&owner).await;
        c.end(&id, JobTerminal::Completed).await;
        let source = c.row(&id).await;
        let elsewhere = if source.deployment == second {
            c.w.deployment
        } else {
            second
        };
        sqlx::query!(
            "UPDATE async_jobs SET deployment_id = $2 WHERE job_id = $1",
            id,
            to_uuid(elsewhere.ulid())
        )
        .execute(&c.w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let request = || RequestId::from_ulid(Ulid::new());
        let remix = c
            .service
            .remix(
                &owner,
                request(),
                &id,
                serde_json::from_value(json!({"prompt": "again"})).unwrap(),
            )
            .await
            .unwrap();
        let edit = c
            .service
            .edit(
                &owner,
                request(),
                serde_json::from_value(json!({"prompt": "brighter", "video": {"id": id}})).unwrap(),
            )
            .await
            .unwrap();
        let extension = c
            .service
            .extend(
                &owner,
                request(),
                serde_json::from_value(
                    json!({"prompt": "go on", "video": {"id": id}, "seconds": "6"}),
                )
                .unwrap(),
            )
            .await
            .unwrap();
        let sent = locked(&c.stub.submitted).clone();
        assert_eq!(sent.len(), 4);
        for (request, deployment) in &sent[1..] {
            assert_eq!(
                *deployment, elsewhere,
                "the job runs on the source's deployment"
            );
            let source_ref = match request {
                VideoRequest::Remix { source, .. }
                | VideoRequest::Edit { source, .. }
                | VideoRequest::Extend { source, .. } => source.expose().to_owned(),
                VideoRequest::Create(_)
                | VideoRequest::CreateFromReference { .. }
                | VideoRequest::Character { .. } => panic!("a derived job is not a create"),
            };
            assert_eq!(source_ref, PROVIDER_JOB, "the provider is sent its own id");
        }
        assert_eq!(
            c.reserved(&remix.id).await,
            dec("0.4"),
            "the source's length"
        );
        assert_eq!(c.reserved(&edit.id).await, dec("0.4"));
        assert_eq!(
            c.reserved(&extension.id).await,
            dec("1.0"),
            "the source's length plus 6 s"
        );
        c.w.close().await;
    })
    .await;
}

async fn remix_of(c: &Clips, p: &Principal, id: &str) -> Result<video::Video, AppError> {
    c.service
        .remix(
            p,
            RequestId::from_ulid(Ulid::new()),
            id,
            serde_json::from_value(json!({"prompt": "again"})).unwrap(),
        )
        .await
}

#[tokio::test]
async fn a_source_must_be_finished_and_completed() {
    bounded(async {
        let c = clips_world("video_source_state", Some(FailedJobBilling::Free)).await;
        let owner = c.w.owner().await;
        let running = c.made(&owner).await;
        let failed = c.made(&owner).await;
        c.end(&failed, JobTerminal::Failed).await;
        let before = c.submits();
        let not_ready = remix_of(&c, &owner, &running).await.unwrap_err();
        assert!(
            matches!(not_ready, AppError::ResourceNotReady),
            "{not_ready:?}"
        );
        let not_completed = remix_of(&c, &owner, &failed).await.unwrap_err();
        assert!(
            matches!(not_completed, AppError::InvalidRequest { .. }),
            "{not_completed:?}"
        );
        assert_eq!(c.submits(), before);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_video_entry_point_enforces_ownership() {
    bounded(async {
        let mut c = clips_world("video_ownership", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let peer = c.w.peer().await;
        let other = c.w.other_team().await;
        let id = c.made(&owner).await;
        c.end(&id, JobTerminal::Completed).await;
        let before = c.submits();
        let ghost = ManagedId::generate("video", Ulid::new())
            .unwrap()
            .to_string();
        let foreign_kind = ManagedId::generate("batch", Ulid::new())
            .unwrap()
            .to_string();
        for (who, name) in [(&peer, "peer"), (&other, "other team")] {
            for (what, target) in [
                ("own", &id),
                ("ghost", &ghost),
                ("other kind", &foreign_kind),
                ("garbage", &"not an id".to_owned()),
            ] {
                let at = format!("{name} {what}");
                let request = || RequestId::from_ulid(Ulid::new());
                let results: Vec<(&str, AppError)> = vec![
                    ("get", c.service.get(who, target).await.unwrap_err()),
                    ("delete", c.service.delete(who, target).await.unwrap_err()),
                    (
                        "content",
                        match c.service.content(who, target).await {
                            Ok(_) => panic!("{at} content was served"),
                            Err(error) => error,
                        },
                    ),
                    (
                        "remix",
                        c.service
                            .remix(
                                who,
                                request(),
                                target,
                                serde_json::from_value(json!({"prompt": "x"})).unwrap(),
                            )
                            .await
                            .unwrap_err(),
                    ),
                    (
                        "edit",
                        c.service
                            .edit(
                                who,
                                request(),
                                serde_json::from_value(
                                    json!({"prompt": "x", "video": {"id": target}}),
                                )
                                .unwrap(),
                            )
                            .await
                            .unwrap_err(),
                    ),
                    (
                        "extension",
                        c.service
                            .extend(
                                who,
                                request(),
                                serde_json::from_value(
                                    json!({"prompt": "x", "video": {"id": target}}),
                                )
                                .unwrap(),
                            )
                            .await
                            .unwrap_err(),
                    ),
                ];
                for (entry, error) in results {
                    assert!(
                        matches!(error, AppError::NotFound),
                        "{at} {entry}: {error:?}"
                    );
                }
            }
            assert!(
                c.service
                    .list(who, None, None)
                    .await
                    .unwrap()
                    .data
                    .is_empty()
            );
        }
        assert_eq!(c.submits(), before, "no refusal reached the provider");
        assert_eq!(
            c.service.list(&owner, None, None).await.unwrap().data.len(),
            1
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn content_streams_only_for_a_completed_clip_and_delete_hides_the_job() {
    bounded(async {
        let c = clips_world("video_content", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        match c.service.content(&owner, &id).await {
            Err(AppError::ResourceNotReady) => {}
            other => panic!("a clip that is not done has no content: {:?}", other.err()),
        }
        let running_delete = c.service.delete(&owner, &id).await.unwrap_err();
        assert!(
            matches!(running_delete, AppError::ResourceNotReady),
            "{running_delete:?}"
        );
        c.end(&id, JobTerminal::Completed).await;
        let bytes: Vec<Bytes> = c
            .service
            .content(&owner, &id)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(bytes.concat(), b"abcdef");
        c.service.delete(&owner, &id).await.unwrap();
        let gone = c.service.get(&owner, &id).await.unwrap_err();
        assert!(matches!(gone, AppError::NotFound), "{gone:?}");
        c.w.close().await;
    })
    .await;
}

fn multipart(parts: &[(&str, Option<&str>, &str)]) -> (HeaderMap, BodyStream) {
    let mut raw = Vec::new();
    for (name, file, value) in parts {
        raw.extend_from_slice(
            format!("--XB\r\nContent-Disposition: form-data; name=\"{name}\"").as_bytes(),
        );
        if let Some(file) = file {
            raw.extend_from_slice(
                format!("; filename=\"{file}\"\r\nContent-Type: image/png").as_bytes(),
            );
        }
        raw.extend_from_slice(format!("\r\n\r\n{value}\r\n").as_bytes());
    }
    raw.extend_from_slice(b"--XB--\r\n");
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("multipart/form-data; boundary=XB"),
    );
    let items: Vec<Result<Bytes, BodyError>> = vec![Ok(Bytes::from(raw))];
    (headers, stream::iter(items).boxed())
}

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nIHDR-and-the-rest";

fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut bytes = u32::try_from(payload.len() + 8)
        .unwrap()
        .to_be_bytes()
        .to_vec();
    bytes.extend_from_slice(kind);
    bytes.extend_from_slice(payload);
    bytes
}

/// An ISO base media file whose `mvhd` header declares `seconds`.
fn mp4_of(seconds: u32) -> Vec<u8> {
    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&(seconds * 1000).to_be_bytes());
    let moov = boxed(b"moov", &boxed(b"mvhd", &mvhd));
    [boxed(b"ftyp", b"isom\0\0\0\0isom"), moov].concat()
}

fn upload(texts: &[(&str, &str)], files: &[(&str, &str, &str, &[u8])]) -> (HeaderMap, BodyStream) {
    let mut raw = Vec::new();
    for (name, value) in texts {
        raw.extend_from_slice(
            format!("--XB\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
                .as_bytes(),
        );
    }
    for (name, file, content_type, data) in files {
        raw.extend_from_slice(
            format!(
                "--XB\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\nContent-Type: {content_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        raw.extend_from_slice(data);
        raw.extend_from_slice(b"\r\n");
    }
    raw.extend_from_slice(b"--XB--\r\n");
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("multipart/form-data; boundary=XB"),
    );
    let items: Vec<Result<Bytes, BodyError>> = vec![Ok(Bytes::from(raw))];
    (headers, stream::iter(items).boxed())
}

#[tokio::test]
async fn a_multipart_create_takes_text_fields_and_one_reference_file() {
    bounded(async {
        let c = clips_world("video_form", Some(FailedJobBilling::Charged)).await;
        let (headers, body) = multipart(&[
            ("model", None, MODEL),
            ("prompt", None, "a cat"),
            ("seconds", None, "8"),
        ]);
        let (req, reference) = c.service.form(&headers, body).await.unwrap();
        assert_eq!(req.prompt, "a cat");
        assert_eq!(req.model.as_deref(), Some(MODEL));
        assert_eq!(req.seconds.as_deref(), Some("8"));
        assert!(reference.is_none());
        let (headers, body) = upload(
            &[("model", MODEL), ("prompt", "a cat")],
            &[("input_reference", "a.png", "image/png", PNG)],
        );
        let (_, reference) = c.service.form(&headers, body).await.unwrap();
        let reference = reference.expect("the reference file is staged");
        assert_eq!(reference.field, "input_reference");
        assert_eq!(reference.filename.as_deref(), Some("a.png"));
        assert_eq!(reference.data.as_ref(), PNG);
        let refusals = [
            (
                "a second reference",
                upload(
                    &[("model", MODEL), ("prompt", "a")],
                    &[
                        ("input_reference", "a.png", "image/png", PNG),
                        ("input_reference", "b.png", "image/png", PNG),
                    ],
                ),
            ),
            (
                "the character's file name",
                upload(
                    &[("model", MODEL), ("prompt", "a")],
                    &[("video", "a.mp4", "video/mp4", &mp4_of(2))],
                ),
            ),
            (
                "a field the call does not take",
                upload(&[("model", MODEL), ("prompt", "a"), ("name", "hero")], &[]),
            ),
            (
                "bytes that are not the declared type",
                upload(
                    &[("model", MODEL), ("prompt", "a")],
                    &[("input_reference", "a.png", "image/png", b"not a png")],
                ),
            ),
        ];
        for (what, (headers, body)) in refusals {
            assert!(
                c.service.form(&headers, body).await.is_err(),
                "{what} was accepted"
            );
        }
        let (headers, body) = multipart(&[
            ("model", None, MODEL),
            ("prompt", None, "a"),
            ("prompt", None, "b"),
        ]);
        let repeated = c.service.form(&headers, body).await.unwrap_err();
        assert!(
            matches!(repeated, AppError::InvalidRequest { .. }),
            "{repeated:?}"
        );
        let (headers, body) = multipart(&[("model", None, MODEL)]);
        let no_prompt = c.service.form(&headers, body).await.unwrap_err();
        assert!(
            matches!(no_prompt, AppError::InvalidRequest { .. }),
            "{no_prompt:?}"
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_reference_upload_reaches_the_provider_and_is_bounded_like_a_plain_create() {
    bounded(async {
        let c = clips_world("video_reference", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let (headers, body) = upload(
            &[
                ("model", MODEL),
                ("prompt", "a cat"),
                ("seconds", "4"),
                ("size", "1280x720"),
            ],
            &[("input_reference", "ref.png", "image/png", PNG)],
        );
        let (req, reference) = c.service.form(&headers, body).await.unwrap();
        let made = c
            .service
            .create(&owner, RequestId::from_ulid(Ulid::new()), req, reference)
            .await
            .unwrap();
        assert_eq!(c.reserved(&made.id).await, dec("0.4"));
        let sent = locked(&c.stub.submitted).clone();
        let [(VideoRequest::CreateFromReference { request, reference }, _)] = sent.as_slice()
        else {
            panic!("one create with a reference was sent: {sent:?}");
        };
        assert_eq!(request.model.as_deref(), Some(UPSTREAM));
        assert_eq!(reference.data.as_ref(), PNG);
        c.w.close().await;
    })
    .await;
}

async fn made_character(
    c: &Clips,
    p: &Principal,
    clip: (&str, &str, &str, &[u8]),
) -> Result<video::Character, AppError> {
    let (headers, body) = upload(&[("model", MODEL), ("name", "hero")], &[clip]);
    let form = c.service.character_form(&headers, body).await?;
    c.service
        .create_character(p, RequestId::from_ulid(Ulid::new()), form)
        .await
}

async fn priced_for_input(c: &Clips) {
    c.w.rig
        .publish_price_override(UPSTREAM, "input_cost_per_video_per_second", json!(0.05))
        .await;
}

#[tokio::test]
async fn a_character_is_metered_by_the_seconds_of_its_clip_and_settles_on_them() {
    bounded(async {
        let c = clips_world("video_character", Some(FailedJobBilling::Charged)).await;
        priced_for_input(&c).await;
        let owner = c.w.owner().await;
        let mp4 = mp4_of(3);
        let character = made_character(&c, &owner, ("video", "hero.mp4", "video/mp4", &mp4))
            .await
            .unwrap();
        assert_eq!(character.object.as_deref(), Some("character"));
        assert_eq!(character.name, "hero");
        assert_eq!(
            c.reserved(&character.id).await,
            dec("0.15"),
            "3 seconds at 0.05"
        );
        let sent = locked(&c.stub.submitted).clone();
        let [(VideoRequest::Character { name, clip }, _)] = sent.as_slice() else {
            panic!("one character was sent: {sent:?}");
        };
        assert_eq!(name, "hero");
        assert_eq!(clip.data.as_ref(), mp4.as_slice());
        let op = c.row(&character.id).await.operation;
        c.end(&character.id, JobTerminal::Completed).await;
        assert_eq!(c.w.settled_amount(op).await, Some(dec("0.15")));
        assert_eq!(
            c.stub.finalizes.load(Ordering::SeqCst),
            0,
            "a character is charged what its creation recorded"
        );
        let read = c.service.character(&owner, &character.id).await.unwrap();
        assert_eq!(
            read.id, character.id,
            "the client is never shown the provider's id"
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_character_without_an_input_price_is_refused_at_admission() {
    bounded(async {
        let c = clips_world("video_character_unpriced", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let mp4 = mp4_of(3);
        let error = made_character(&c, &owner, ("video", "hero.mp4", "video/mp4", &mp4))
            .await
            .unwrap_err();
        assert!(
            matches!(error, AppError::Admission(AdmissionFailure::Unboundable(_))),
            "{error:?}"
        );
        assert_eq!(c.submits(), 0, "nothing reached the provider");
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_character_needs_a_named_video_whose_length_its_header_declares() {
    bounded(async {
        let c = clips_world("video_character_input", Some(FailedJobBilling::Charged)).await;
        priced_for_input(&c).await;
        let owner = c.w.owner().await;
        let no_header = boxed(b"ftyp", b"isom\0\0\0\0isom");
        let zero = mp4_of(0);
        let good = mp4_of(2);
        for (what, clip) in [
            ("an image", ("video", "a.png", "image/png", PNG)),
            (
                "no length",
                ("video", "a.mp4", "video/mp4", no_header.as_slice()),
            ),
            (
                "zero length",
                ("video", "a.mp4", "video/mp4", zero.as_slice()),
            ),
            (
                "the wrong part name",
                ("input_reference", "a.mp4", "video/mp4", good.as_slice()),
            ),
        ] {
            let error = made_character(&c, &owner, clip).await.unwrap_err();
            assert!(
                matches!(error, AppError::InvalidRequest { .. }),
                "{what}: {error:?}"
            );
        }
        for texts in [
            vec![("model", MODEL)],
            vec![("model", MODEL), ("name", "")],
            vec![("name", "hero")],
        ] {
            let (headers, body) =
                upload(&texts, &[("video", "a.mp4", "video/mp4", good.as_slice())]);
            let refused = match c.service.character_form(&headers, body).await {
                Ok(form) => c
                    .service
                    .create_character(&owner, RequestId::from_ulid(Ulid::new()), form)
                    .await
                    .unwrap_err(),
                Err(error) => error,
            };
            assert!(
                matches!(refused, AppError::InvalidRequest { .. }),
                "{texts:?}: {refused:?}"
            );
        }
        assert_eq!(c.submits(), 0);
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_character_is_private_to_its_owner_and_is_never_taken_for_a_video() {
    bounded(async {
        let mut c = clips_world("video_character_scope", Some(FailedJobBilling::Charged)).await;
        priced_for_input(&c).await;
        let owner = c.w.owner().await;
        let peer = c.w.peer().await;
        let other = c.w.other_team().await;
        let mp4 = mp4_of(2);
        let character = made_character(&c, &owner, ("video", "hero.mp4", "video/mp4", &mp4))
            .await
            .unwrap()
            .id;
        let clip = c.made(&owner).await;
        c.end(&character, JobTerminal::Completed).await;
        c.end(&clip, JobTerminal::Completed).await;
        let before = c.submits();
        assert!(c.service.character(&owner, &character).await.is_ok());
        for (who, name) in [(&peer, "peer"), (&other, "other team")] {
            let error = c.service.character(who, &character).await.unwrap_err();
            assert!(matches!(error, AppError::NotFound), "{name}: {error:?}");
        }
        let video_as_character = c.service.character(&owner, &clip).await.unwrap_err();
        assert!(
            matches!(video_as_character, AppError::NotFound),
            "{video_as_character:?}"
        );
        let character_as_video = [
            ("get", c.service.get(&owner, &character).await.unwrap_err()),
            (
                "content",
                match c.service.content(&owner, &character).await {
                    Ok(_) => panic!("a character has no content"),
                    Err(error) => error,
                },
            ),
            ("remix", remix_of(&c, &owner, &character).await.unwrap_err()),
        ];
        for (entry, error) in character_as_video {
            assert!(matches!(error, AppError::NotFound), "{entry}: {error:?}");
        }
        let listed = c.service.list(&owner, None, None).await.unwrap();
        assert_eq!(
            listed
                .data
                .iter()
                .map(|v| v.id.as_str())
                .collect::<Vec<_>>(),
            vec![clip.as_str()],
            "the list holds videos only"
        );
        assert_eq!(c.submits(), before, "no refusal reached the provider");
        c.w.close().await;
    })
    .await;
}

async fn derive_all(
    c: &Clips,
    p: &Principal,
    id: &str,
) -> Vec<(&'static str, Result<video::Video, AppError>)> {
    let request = || RequestId::from_ulid(Ulid::new());
    vec![
        ("remix", remix_of(c, p, id).await),
        (
            "edit",
            c.service
                .edit(
                    p,
                    request(),
                    serde_json::from_value(json!({"prompt": "x", "video": {"id": id}})).unwrap(),
                )
                .await,
        ),
        (
            "extension",
            c.service
                .extend(
                    p,
                    request(),
                    serde_json::from_value(json!({"prompt": "x", "video": {"id": id}})).unwrap(),
                )
                .await,
        ),
    ]
}

#[tokio::test]
async fn a_derived_job_is_judged_against_what_the_caller_may_use_now() {
    bounded(async {
        let c = clips_world("video_reauthorize", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        let id = c.made(&owner).await;
        c.end(&id, JobTerminal::Completed).await;
        let pool = c.w.rig.stack.fx.h.pool.clone();
        let (group, deployment) = (to_uuid(c.w.group.ulid()), to_uuid(c.w.deployment.ulid()));
        let other =
            c.w.rig
                .group("other-video", ModelGroupKind::Exact, GroupPolicy::default())
                .await;
        let mut c = c;
        for (entry, result) in derive_all(&c, &owner, &id).await {
            assert!(result.is_ok(), "still valid: {entry}: {:?}", result.err());
        }
        let expected = c.submits();
        assert_eq!(expected, 4);

        sqlx::query!(
            "UPDATE deployments SET admin_state = 'disabled' WHERE id = $1",
            deployment
        )
        .execute(&pool)
        .await
        .unwrap();
        c.w.rig.publish().await;
        for (entry, result) in derive_all(&c, &owner, &id).await {
            let error = result.unwrap_err();
            assert!(
                matches!(error, AppError::ModelNotFound),
                "disabled {entry}: {error:?}"
            );
        }
        sqlx::query!(
            "UPDATE deployments SET admin_state = 'enabled' WHERE id = $1",
            deployment
        )
        .execute(&pool)
        .await
        .unwrap();

        sqlx::query!(
            "UPDATE deployments SET model_group_id = $2 WHERE id = $1",
            deployment,
            to_uuid(other.ulid())
        )
        .execute(&pool)
        .await
        .unwrap();
        c.w.rig.publish().await;
        for (entry, result) in derive_all(&c, &owner, &id).await {
            let error = result.unwrap_err();
            assert!(
                matches!(error, AppError::ModelNotFound),
                "moved {entry}: {error:?}"
            );
        }
        sqlx::query!(
            "UPDATE deployments SET model_group_id = $2 WHERE id = $1",
            deployment,
            group
        )
        .execute(&pool)
        .await
        .unwrap();
        c.w.rig.publish().await;
        for (entry, result) in derive_all(&c, &owner, &id).await {
            assert!(result.is_ok(), "restored {entry}: {:?}", result.err());
        }
        let before = c.submits();

        sqlx::query!("DELETE FROM grants WHERE model_group_id = $1", group)
            .execute(&pool)
            .await
            .unwrap();
        c.w.rig.publish().await;
        for (entry, result) in derive_all(&c, &owner, &id).await {
            let error = result.unwrap_err();
            assert!(
                matches!(error, AppError::ModelNotFound),
                "revoked {entry}: {error:?}"
            );
        }
        assert_eq!(c.submits(), before, "no refused job reached the provider");
        assert_eq!(
            expected + 3,
            before,
            "the refusals before the restore sent nothing"
        );
        c.w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_video_list_limit_of_zero_or_above_one_hundred_is_a_bad_request_not_clamped() {
    bounded(async {
        let c = clips_world("video_list_limit", Some(FailedJobBilling::Charged)).await;
        let owner = c.w.owner().await;
        for limit in [0, 101] {
            let refused = c.service.list(&owner, None, Some(limit)).await.unwrap_err();
            assert!(
                matches!(refused, AppError::InvalidRequest { .. }),
                "limit {limit}: {refused:?}"
            );
        }
        assert!(
            c.service.list(&owner, None, Some(100)).await.is_ok(),
            "the cap is served"
        );
        c.w.close().await;
    })
    .await;
}
