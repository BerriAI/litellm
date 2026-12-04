//! P4 provider ports (Task 4): the registry's one-adapter-per-entry rule covers every new family,
//! a port an adapter does not hold is absent, and the typed stubs implement the new traits.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::Timeouts;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::usage::Usage;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, DeleteOutcome, DeploymentView, FamilyPorts, JobPoll, JobTerminal, ProviderId,
    ProviderJobRef, ProviderPorts, ProviderRegistry, ProviderResourceRef, RegistryError,
    ResolvedCredentials,
};
use litellm_ports::session::{ClientFrameBytes, SessionOpen, UpstreamEvent};
use litellm_protocol::{batches, files, realtime, responses};
use litellm_test_suite::stubs::{
    StubBound, StubFiles, StubJobs, StubRealtime, StubRefusing, StubResponses,
};
use serde_json::json;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

struct Family {
    name: &'static str,
    set: fn(&mut FamilyPorts, Arc<StubRefusing>),
    has: fn(&FamilyPorts) -> bool,
}

macro_rules! family {
    ($field:ident) => {
        Family {
            name: stringify!($field),
            set: |ports, stub| ports.$field = Some(stub),
            has: |ports| ports.$field.is_some(),
        }
    };
}

fn families() -> Vec<Family> {
    vec![
        family!(images),
        family!(audio),
        family!(moderations),
        family!(rerank),
        family!(ocr),
        family!(video),
        family!(realtime),
        family!(files),
        family!(batches),
        family!(fine_tuning),
        family!(assistants),
        family!(containers),
        family!(evals),
        family!(vector_stores),
        family!(skills),
        family!(interactions),
        family!(gemini_generate),
        family!(compact),
    ]
}

fn id(name: &str) -> ProviderId {
    ProviderId(name.to_owned())
}

fn entry(host: &'static str, families: FamilyPorts) -> ProviderPorts {
    ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families,
        bound: Arc::new(StubBound { id: host }),
    }
}

fn usage(input: u64, output: u64) -> Usage {
    Usage {
        input_uncached: input,
        output_text: output,
        ..Usage::default()
    }
}

fn file(file_id: &str) -> files::File {
    serde_json::from_value(json!({"id": file_id, "purpose": "batch"})).unwrap()
}

fn batch(status: &str) -> batches::Batch {
    serde_json::from_value(json!({"id": "batch_1", "status": status})).unwrap()
}

fn row() -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: "openai".to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse("http://127.0.0.1:1/").unwrap(),
        },
        upstream_model: "m".to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

#[test]
fn registry_rejects_mixed_ports_for_new_families() {
    let mixed = FamilyPorts {
        files: Some(Arc::new(StubFiles {
            id: "openai",
            reference: "file-up",
            file: file("file-up"),
            content: Vec::new(),
            delete: DeleteOutcome::Deleted,
        })),
        batches: Some(Arc::new(StubJobs {
            id: "anthropic",
            job: "job-up",
            polls: Mutex::new(VecDeque::new()),
            usage: Usage::default(),
        })),
        ..FamilyPorts::default()
    };
    assert_eq!(
        ProviderRegistry::new([entry("openai", mixed)]).err(),
        Some(RegistryError::MixedPorts {
            expected: id("openai"),
            found: id("anthropic"),
        })
    );

    for family in families() {
        let mut ports = FamilyPorts::default();
        (family.set)(&mut ports, Arc::new(StubRefusing { id: "intruder" }));
        assert_eq!(
            ProviderRegistry::new([entry("host", ports)]).err(),
            Some(RegistryError::MixedPorts {
                expected: id("host"),
                found: id("intruder"),
            }),
            "family {} escapes the mixed-ports check",
            family.name
        );
    }
}

#[test]
fn one_adapter_may_hold_every_new_family() {
    let mut ports = FamilyPorts::default();
    for family in families() {
        (family.set)(&mut ports, Arc::new(StubRefusing { id: "host" }));
    }
    let registry = ProviderRegistry::new([entry("host", ports)]).unwrap();
    let held = &registry.get(&id("host")).unwrap().families;
    for family in families() {
        assert!((family.has)(held), "family {} not held", family.name);
    }
}

#[test]
fn provider_without_port_is_filtered_by_capability() {
    let names = families()
        .iter()
        .map(|family| family.name)
        .collect::<Vec<_>>();
    let hosts: Vec<&'static str> = vec![
        "h_images",
        "h_audio",
        "h_moderations",
        "h_rerank",
        "h_ocr",
        "h_video",
        "h_realtime",
        "h_files",
        "h_batches",
        "h_fine_tuning",
        "h_assistants",
        "h_containers",
        "h_evals",
        "h_vector_stores",
        "h_skills",
        "h_interactions",
        "h_gemini_generate",
        "h_compact",
    ];
    assert_eq!(names.len(), hosts.len());

    let entries = families()
        .into_iter()
        .zip(hosts.iter().copied())
        .map(|(family, host)| {
            let mut ports = FamilyPorts::default();
            (family.set)(&mut ports, Arc::new(StubRefusing { id: host }));
            entry(host, ports)
        });
    let registry = ProviderRegistry::new(entries).unwrap();

    for (family, owner) in families().iter().zip(&hosts) {
        let offering = hosts
            .iter()
            .filter(|host| {
                registry
                    .get(&id(host))
                    .is_some_and(|ports| (family.has)(&ports.families))
            })
            .collect::<Vec<_>>();
        assert_eq!(offering, vec![owner], "family {}", family.name);
    }
}

#[test]
fn provider_refs_never_debug_print_the_upstream_id() {
    let resource = ProviderResourceRef::new("file-secret-123");
    let job = ProviderJobRef::new("batch-secret-456");
    let printed = format!("{resource:?} {job:?} {:?}", Some(&resource));
    assert!(!printed.contains("secret"), "{printed}");
    assert_eq!(resource.expose(), "file-secret-123");
    assert_eq!(job.expose(), "batch-secret-456");
}

pub(super) struct Target {
    row: DeploymentRow,
    base: Url,
}

impl Target {
    pub(super) fn new() -> Target {
        Target {
            row: row(),
            base: Url::parse("http://127.0.0.1:1/").unwrap(),
        }
    }

    pub(super) fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: None,
        }
    }
}

#[tokio::test]
async fn stub_ports_implement_every_new_trait() {
    let target = Target::new();
    let view = target.view();
    let creds = ResolvedCredentials::None;

    let mut ports = FamilyPorts::default();
    for family in families() {
        (family.set)(&mut ports, Arc::new(StubRefusing { id: "host" }));
    }
    let refusing = ports.files.as_ref().unwrap();
    let refused = refusing
        .get_on(&view, &creds, &ProviderResourceRef::new("any"))
        .await
        .unwrap_err();
    assert!(!refused.sent);

    let files = StubFiles {
        id: "host",
        reference: "file-up-1",
        file: file("file-up-1"),
        content: vec![Bytes::from_static(b"ab"), Bytes::from_static(b"cd")],
        delete: DeleteOutcome::AlreadyGone,
    };
    let any = ProviderResourceRef::new("file-up-1");
    assert_eq!(
        litellm_ports::provider::FilesProvider::get_on(&files, &view, &creds, &any)
            .await
            .unwrap()
            .id,
        "file-up-1"
    );
    assert_eq!(
        litellm_ports::provider::FilesProvider::delete_on(&files, &view, &creds, &any)
            .await
            .unwrap(),
        DeleteOutcome::AlreadyGone
    );
    let content = litellm_ports::provider::FilesProvider::content_on(&files, &view, &creds, &any)
        .await
        .unwrap()
        .map(Result::unwrap)
        .collect::<Vec<_>>()
        .await;
    assert_eq!(content.concat(), b"abcd");

    let jobs = StubJobs {
        id: "host",
        job: "job-1",
        polls: Mutex::new(VecDeque::from([
            JobPoll::Running(batch("in_progress")),
            JobPoll::Terminal(batch("completed"), JobTerminal::Completed),
        ])),
        usage: usage(120, 30),
    };
    let job = ProviderJobRef::new("job-1");
    let poll = || litellm_ports::provider::BatchesProvider::poll(&jobs, &view, &creds, &job);
    assert!(matches!(poll().await.unwrap(), JobPoll::Running(b) if b.status == "in_progress"));
    let JobPoll::Terminal(done, JobTerminal::Completed) = poll().await.unwrap() else {
        panic!("the second poll is terminal");
    };
    assert!(matches!(poll().await.unwrap(), JobPoll::NotFound));
    assert_eq!(
        litellm_ports::provider::BatchesProvider::finalize(&jobs, &view, &creds, &job, &done)
            .await
            .unwrap(),
        usage(120, 30)
    );
}

#[tokio::test]
async fn stub_responses_answers_with_the_given_usage() {
    let target = Target::new();
    let view = target.view();
    let creds = ResolvedCredentials::None;
    let span = tracing::Span::none();
    let stub = StubResponses {
        id: "host",
        response: serde_json::from_value(json!({"id": "resp_1", "model": "m", "output": []}))
            .unwrap(),
        compact: serde_json::from_value(json!({"id": "cmp_1", "output": []})).unwrap(),
        usage: usage(7, 3),
    };
    let request: responses::CompactRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi"})).unwrap();
    let call = Call {
        request,
        deployment: &view,
        credentials: &creds,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span: &span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    };
    let (compacted, billed) = litellm_ports::provider::CompactProvider::compact(&stub, call)
        .await
        .unwrap();
    assert_eq!(compacted.id, "cmp_1");
    assert_eq!(billed, usage(7, 3));
}

#[tokio::test]
async fn stub_realtime_plays_events_records_frames_and_closes() {
    let target = Target::new();
    let view = target.view();
    let creds = ResolvedCredentials::None;
    let done: realtime::ServerEvent = serde_json::from_value(json!({
        "type": "response.done",
        "response": {"id": "r1", "status": "completed", "usage": {"total_tokens": 5}}
    }))
    .unwrap();
    let stub = StubRealtime::new("host", vec![done]);
    let open = SessionOpen {
        query: vec![("intent".to_owned(), "transcription".to_owned())],
        max_response_output_tokens: None,
        cancel: CancellationToken::new(),
    };
    let mut session = litellm_ports::session::RealtimeProvider::connect(&stub, &view, &creds, open)
        .await
        .unwrap();

    session
        .sink
        .send(ClientFrameBytes(Bytes::from_static(b"{\"type\":\"ping\"}")))
        .await
        .unwrap();
    assert_eq!(
        *stub.sent.lock().unwrap(),
        vec![Bytes::from_static(b"{\"type\":\"ping\"}")]
    );

    let first = session.events.next().await.unwrap().unwrap();
    assert!(matches!(
        first,
        UpstreamEvent::Event(event) if matches!(*event, realtime::ServerEvent::ResponseDone(_))
    ));
    assert!(session.events.next().await.is_none());

    assert!(!stub.closed.load(Ordering::SeqCst));
    session.close().await;
    assert!(stub.closed.load(Ordering::SeqCst));
}
