//! The RAG ingest over the real managed-resource stack (plan Task 33; design §8.23.8): a document
//! becomes a managed file attached to a managed vector store, for the principal's own stores only.
//!
//! D2 exception (plan Global Constraints): the provider side is the typed `StubStores` (vector
//! stores) and `UploadFiles` (files) behind one provider id, the PDF extractor is a typed stub
//! that answers what the test scripts (the real extractor is tested in `infra_documents`), and the
//! chat and OCR upstreams are the rig's typed stubs. Ownership, limits, the file and store
//! records, the compensation and the admission run for real against PostgreSQL.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::{BoxFuture, join_all};
use futures_util::stream::BoxStream;
use futures_util::{StreamExt, stream};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::inference::rag::{
    IngestCall, IngestLimits, IngestSource, RagIngest, UploadedBytes,
};
use litellm_app::resources::files::{FilesConfig, FilesEndpoint, FilesService};
use litellm_app::resources::vector_store_api::VectorStoreResources;
use litellm_app::resources::vector_stores::{
    FileCopier, VectorStoreFilesEndpoint, VectorStores, VectorStoresEndpoint,
};
use litellm_app::resources::{Deleters, ResourcesConfig};
use litellm_app::uploads::{BodyLimits, BodyStream};
use litellm_domain::limits::LimitPolicy;
use litellm_domain::router::Timeouts;
use litellm_infra_http::multipart::MultipartUploadParser;
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use litellm_ports::blob::BlobError;
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};
use litellm_ports::provider::{FamilyPorts, FilesProvider, ProviderPorts, ProviderRegistry};
use litellm_ports::upload::BodyError;
use litellm_protocol::vector_stores::VectorStore;
use litellm_test_suite::stubs::StubBound;
use serde_json::{Value, json};

use super::super::files::UploadFiles;
use super::{NoCredentials, PROVIDER, Vs, create_req, locked, vs_world};
use crate::app::inference::images::{OCR_MODEL, media_group};
use crate::infra_postgres::billing::monthly;
use crate::support::{bounded, capture_logs};

const PDF_HEAD: &[u8] = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n";

/// A PDF extractor that answers what the test scripts and counts the documents it was given.
struct StubPdf {
    answer: Mutex<Result<String, DocError>>,
    seen: AtomicUsize,
}

impl PdfExtractor for StubPdf {
    fn extract_text<'a>(
        &'a self,
        mut body: BoxStream<'a, Result<Bytes, BlobError>>,
        _: PdfLimits,
    ) -> BoxFuture<'a, Result<String, DocError>> {
        Box::pin(async move {
            while body.next().await.is_some() {}
            self.seen.fetch_add(1, Ordering::SeqCst);
            self.answer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        })
    }
}

struct Ingesting {
    v: Vs,
    ingest: Arc<RagIngest<crate::app::inference::rig::Api>>,
    provider_files: Arc<UploadFiles>,
    pdf: Arc<StubPdf>,
    owner: Arc<Principal>,
    store: VectorStore,
    /// The managed resource service the store lives in.
    service: Arc<litellm_app::resources::ManagedResourceService>,
    /// The vector store use cases the search of an administrator runs on.
    stores: Arc<VectorStoreResources<crate::app::inference::rig::Api>>,
}

/// A world with a chat group of two deployments of one provider that serves both files and
/// vector stores, a store of the owner's team, and the ingest service over all of it.
async fn ingesting(case: &str, limits: impl FnOnce(&mut IngestLimits)) -> Ingesting {
    let v = vs_world(case, 2, false).await;
    let provider_files = UploadFiles::new(PROVIDER);
    let combined = ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: FamilyPorts {
            files: Some(Arc::clone(&provider_files) as Arc<dyn FilesProvider>),
            vector_stores: Some(
                Arc::clone(&v.stub) as Arc<dyn litellm_ports::provider::VectorStoresProvider>
            ),
            ..FamilyPorts::default()
        },
        bound: Arc::new(StubBound { id: PROVIDER }),
    };
    let registry = Arc::new(ProviderRegistry::new([combined]).unwrap());
    let upstream = Arc::new(
        litellm_app::resources::vector_stores::VectorStoreUpstream::new(
            Arc::clone(&registry),
            Arc::new(NoCredentials),
            Timeouts::default(),
        ),
    );
    let files_endpoint = Arc::new(FilesEndpoint::new(
        Arc::clone(&registry),
        Arc::clone(&v.w.rig.svc.credentials),
        Timeouts::default(),
        Duration::from_secs(60),
    ));
    let stores_endpoint = Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream)));
    let store_files_endpoint = Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream)));
    let resources = Arc::new(super::super::service_of(
        &v.w.rig,
        // The `file` kind is served by the real files endpoint alone; the world's stub endpoint has
        // the same kind and would answer first.
        Deleters::default()
            .with(Arc::clone(&files_endpoint))
            .with(Arc::clone(&stores_endpoint))
            .with(Arc::clone(&store_files_endpoint)),
        ResourcesConfig::default(),
    ));
    let files = Arc::new(FilesService::new(
        Arc::clone(&resources),
        Arc::clone(&files_endpoint),
        Arc::new(MultipartUploadParser),
        v.w.rig.svc.snapshot.clone(),
        Arc::clone(&v.w.rig.svc.clock),
        FilesConfig::default(),
    ));
    let copier = Arc::clone(&files_endpoint) as Arc<dyn FileCopier>;
    let search_stores = Arc::new(VectorStoreResources::with_stores(
        Arc::clone(&v.w.rig.svc),
        VectorStores::new(
            Arc::clone(&resources),
            Arc::clone(&stores_endpoint),
            Arc::clone(&store_files_endpoint),
            Arc::clone(&upstream),
            Some(Arc::clone(&copier)),
        ),
    ));
    let stores = VectorStores::new(
        Arc::clone(&resources),
        stores_endpoint,
        store_files_endpoint,
        upstream,
        Some(Arc::clone(&copier)),
    );
    let pdf = Arc::new(StubPdf {
        answer: Mutex::new(Ok("text of the pdf".to_owned())),
        seen: AtomicUsize::new(0),
    });
    let mut bounds = IngestLimits::new(
        64 * 1024 * 1024,
        (100, 1_000_000),
        (Duration::from_secs(30), Duration::from_secs(30)),
    );
    limits(&mut bounds);
    let clients = Arc::new(HttpClients::new(HttpConfig::default()).unwrap());
    let ingest = Arc::new(
        RagIngest::new(
            Arc::clone(&v.w.rig.svc),
            (files, Some(copier)),
            (
                Arc::clone(&pdf) as Arc<dyn PdfExtractor>,
                Arc::new(HttpDocumentFetcher::new(clients, UrlPolicy::public_only())),
            ),
            (Arc::new(MultipartUploadParser), BodyLimits::default()),
            bounds,
        )
        .with_stores(VectorStoreResources::with_stores(
            Arc::clone(&v.w.rig.svc),
            stores,
        )),
    );
    let owner = v.w.owner().await;
    let store =
        v.vs.create(&owner, vec![v.w.group], create_req("docs", &[]))
            .await
            .unwrap();
    Ingesting {
        v,
        ingest,
        provider_files,
        pdf,
        owner,
        store,
        service: resources,
        stores: search_stores,
    }
}

fn call() -> IngestCall {
    IngestCall {
        request_id: litellm_domain::ids::RequestId::from_ulid(ulid::Ulid::new()),
        cancel: tokio_util::sync::CancellationToken::new(),
    }
}

fn options(store: &str, extra: Value) -> Value {
    let mut options = json!({"vector_store": {"vector_store_id": store}});
    if let (Some(options), Some(extra)) = (options.as_object_mut(), extra.as_object()) {
        options.extend(extra.clone());
    }
    options
}

fn document(name: &str, content_type: &str, data: Vec<u8>) -> IngestSource {
    let length = u64::try_from(data.len()).ok();
    IngestSource::Bytes(UploadedBytes {
        filename: name.to_owned(),
        content_type: Some(content_type.to_owned()),
        body: Box::pin(stream::once(std::future::ready(Ok::<Bytes, BodyError>(
            Bytes::from(data),
        )))),
        declared_length: length,
    })
}

fn text(name: &str, body: &str) -> IngestSource {
    document(name, "text/plain", body.as_bytes().to_vec())
}

fn pdf(padding: usize) -> Vec<u8> {
    let mut data = PDF_HEAD.to_vec();
    data.extend(std::iter::repeat_n(b' ', padding));
    data
}

async fn ingest(
    w: &Ingesting,
    principal: &Arc<Principal>,
    options: Value,
    source: IngestSource,
) -> Result<litellm_app::inference::rag::IngestReply, AppError> {
    w.ingest
        .ingest(
            principal,
            call(),
            litellm_app::inference::rag::IngestRequest { options, source },
        )
        .await
}

#[tokio::test]
async fn a_text_document_is_stored_and_attached_to_the_callers_store() {
    bounded(async {
        let w = ingesting("ingest_text", |_| {}).await;
        let reply = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            text("notes.txt", "hello store"),
        )
        .await
        .unwrap();
        assert_eq!(reply.vector_store_id, w.store.id);
        assert_eq!(w.provider_files.received().len(), 2, "on both deployments");
        assert_eq!(locked(&w.v.stub.attached).len(), 1, "attached once");
        let files =
            w.v.vs
                .list_files(&w.owner, &w.store.id, None, 100)
                .await
                .unwrap();
        assert_eq!(files.data.len(), 1);
        assert_eq!(files.data[0].id, reply.file_id);
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn foreign_vector_store_id_anywhere_in_the_request_is_404_before_any_byte_is_read() {
    bounded(async {
        let mut w = ingesting("ingest_foreign_store", |_| {}).await;
        let other = w.v.w.other_team().await;
        let polled = Arc::new(AtomicUsize::new(0));
        let counting = {
            let polled = Arc::clone(&polled);
            let body: BodyStream = Box::pin(stream::poll_fn(move |_| {
                polled.fetch_add(1, Ordering::SeqCst);
                std::task::Poll::Ready(Some(Ok::<Bytes, BodyError>(Bytes::from_static(b"x"))))
            }));
            IngestSource::Bytes(UploadedBytes {
                filename: "notes.txt".to_owned(),
                content_type: Some("text/plain".to_owned()),
                body,
                declared_length: Some(1),
            })
        };
        let refused = ingest(&w, &other, options(&w.store.id, json!({})), counting).await;
        assert!(matches!(refused, Err(AppError::NotFound)), "{refused:?}");
        assert_eq!(polled.load(Ordering::SeqCst), 0, "no byte was read");

        // The caller's own store with a foreign id nested in an option is refused the same way.
        let nested = options(
            &w.store.id,
            json!({"chunking_strategy": {"deeper": {"vector_store_id": w.store.id}}}),
        );
        let own_nested = ingest(&w, &w.owner, nested, text("n.txt", "ok")).await;
        assert!(own_nested.is_ok(), "an own id nested in an option is fine");
        let mut hostile = options(&w.store.id, json!({}));
        hostile["chunking_strategy"] = json!({"vector_store_id": w.store.id});
        let theirs = ingest(&w, &other, hostile, text("n.txt", "ok")).await;
        assert!(matches!(theirs, Err(AppError::NotFound)), "{theirs:?}");
        assert!(
            w.provider_files.received().len() <= 2,
            "only the one own ingest stored"
        );
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn file_id_of_another_team_is_404() {
    bounded(async {
        let mut w = ingesting("ingest_foreign_file", |_| {}).await;
        let theirs = w.v.file(&w.owner, "a").await;
        let other = w.v.w.other_team().await;
        let store =
            w.v.vs
                .create(&other, vec![w.v.w.group], create_req("theirs", &[]))
                .await
                .unwrap();
        let refused = ingest(
            &w,
            &other,
            options(&store.id, json!({})),
            IngestSource::FileId(theirs.clone()),
        )
        .await;
        assert!(matches!(refused, Err(AppError::NotFound)), "{refused:?}");
        assert_eq!(locked(&w.v.stub.attached).len(), 0);
        let own = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            IngestSource::FileId(theirs),
        )
        .await;
        assert!(own.is_ok(), "{own:?}");
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn file_url_to_a_private_range_is_refused_and_nothing_is_stored() {
    bounded(async {
        let w = ingesting("ingest_private_url", |_| {}).await;
        for url in [
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.5/doc.txt",
            "http://[::1]/doc.txt",
            "http://localhost/doc.txt",
            "http://127.0.0.1:9/doc.txt",
        ] {
            let refused = ingest(
                &w,
                &w.owner,
                options(&w.store.id, json!({})),
                IngestSource::Url(url.to_owned()),
            )
            .await;
            assert!(
                matches!(&refused, Err(AppError::InvalidRequest { reason }) if reason.contains("may not be fetched")),
                "{url}: {refused:?}"
            );
        }
        assert!(w.provider_files.received().is_empty());
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn eicar_and_an_upload_over_the_cap_are_refused_and_nothing_is_stored() {
    bounded(async {
        let w = ingesting("ingest_refusals", |limits| limits.max_bytes = 100).await;
        let eicar = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*";
        let refused = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            text("a.txt", eicar),
        )
        .await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{refused:?}"
        );
        let over = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            text("b.txt", &"x".repeat(200)),
        )
        .await;
        assert!(
            matches!(over, Err(AppError::PayloadTooLarge { .. })),
            "{over:?}"
        );
        assert!(
            w.provider_files.received().is_empty(),
            "no refused document is stored"
        );
        assert_eq!(locked(&w.v.stub.attached).len(), 0);
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn pdf_over_the_buffer_limit_is_413_and_a_malformed_pdf_is_a_400() {
    bounded(async {
        let w = ingesting("ingest_pdf_refusals", |limits| {
            limits.pdf_buffer_limit = 1024
        })
        .await;
        let big = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            document("big.pdf", "application/pdf", pdf(4096)),
        )
        .await;
        assert!(
            matches!(big, Err(AppError::PdfTooLargeForInlineExtraction { .. })),
            "{big:?}"
        );
        assert_eq!(
            w.pdf.seen.load(Ordering::SeqCst),
            0,
            "it was never handed to the extractor"
        );

        *w.pdf.answer.lock().unwrap() = Err(DocError::Malformed);
        let broken = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            document("broken.pdf", "application/pdf", pdf(10)),
        )
        .await;
        assert!(
            matches!(broken, Err(AppError::InvalidRequest { .. })),
            "{broken:?}"
        );
        assert!(w.provider_files.received().is_empty());
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn managed_resource_write_failure_is_500_and_the_stored_file_is_cleaned_up() {
    bounded(async {
        let w = ingesting("ingest_attach_failure", |_| {}).await;
        w.v.stub.fail_attach.store(true, Ordering::SeqCst);
        let failed = ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            text("notes.txt", "hello store"),
        )
        .await;
        assert!(matches!(failed, Err(AppError::Internal(_))), "{failed:?}");
        assert_eq!(
            locked(&w.v.stub.attached).len(),
            1,
            "the write was tried once"
        );
        assert!(
            !locked(&w.provider_files.deleted).is_empty(),
            "the file this request stored is deleted again"
        );
        let files =
            w.v.vs
                .list_files(&w.owner, &w.store.id, None, 100)
                .await
                .unwrap();
        assert!(files.data.is_empty(), "nothing is left attached");
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn hard_budget_denial_mid_ingest_stops_and_stores_nothing() {
    bounded(async {
        let mut w = ingesting("ingest_budget", |_| {}).await;
        media_group(&mut w.v.w.rig, "ocr", OCR_MODEL, 1).await;
        let limited = LimitPolicy {
            budget: Some(monthly("0.0000000001")),
            ..LimitPolicy::default()
        };
        sqlx::query!(
            "UPDATE api_keys SET limit_policy = $2 WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(w.v.w.rig.stack.key.key.ulid()),
            serde_json::to_value(&limited).unwrap()
        )
        .execute(w.v.w.rig.pg())
        .await
        .unwrap();
        w.v.w.rig.publish().await;
        let owner = w.v.w.owner().await;
        let denied = ingest(
            &w,
            &owner,
            options(&w.store.id, json!({"ocr": {"model": "ocr"}})),
            document("scan.pdf", "application/pdf", pdf(10)),
        )
        .await;
        assert!(
            matches!(
                denied,
                Err(AppError::Admission(
                    litellm_app::admission::AdmissionFailure::BudgetExceeded { .. }
                ))
            ),
            "{denied:?}"
        );
        assert!(
            w.provider_files.received().is_empty(),
            "nothing was stored after the denial"
        );
        assert_eq!(locked(&w.v.stub.attached).len(), 0);
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_ingests_into_one_store_do_not_lose_attached_files() {
    bounded(async {
        let w = ingesting("ingest_concurrent", |_| {}).await;
        let runs = (0..4).map(|n| {
            let name = format!("doc{n}.txt");
            ingest(
                &w,
                &w.owner,
                options(&w.store.id, json!({})),
                text(&name, &format!("document {n}")),
            )
        });
        let replies = join_all(runs).await;
        let ids: Vec<String> = replies
            .into_iter()
            .map(|reply| reply.unwrap().file_id)
            .collect();
        let files =
            w.v.vs
                .list_files(&w.owner, &w.store.id, None, 100)
                .await
                .unwrap();
        let mut attached: Vec<String> = files.data.into_iter().map(|file| file.id).collect();
        let mut expected = ids;
        attached.sort();
        expected.sort();
        assert_eq!(attached, expected, "every ingested file is attached");
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn document_content_is_never_logged() {
    bounded(async {
        let w = ingesting("ingest_no_content_logs", |_| {}).await;
        let (logs, _guard) = capture_logs();
        ingest(
            &w,
            &w.owner,
            options(&w.store.id, json!({})),
            text("notes.txt", "TOP-SECRET-CONTENT-777"),
        )
        .await
        .unwrap();
        w.v.stub.fail_attach.store(true, Ordering::SeqCst);
        drop(
            ingest(
                &w,
                &w.owner,
                options(&w.store.id, json!({})),
                text("again.txt", "TOP-SECRET-CONTENT-888"),
            )
            .await,
        );
        let logged = logs.text();
        assert!(
            !logged.contains("TOP-SECRET-CONTENT"),
            "the content of a document is not in the logs: {logged}"
        );
        w.v.close().await;
    })
    .await;
}

/// The seat of the one owner the world has: the real principal the rig made for it. The seat of a
/// real owner (membership, activity, scope) is tested against the authenticator.
struct OwnerSeat(Arc<Principal>);

impl litellm_app::auth::OwnerSeats for OwnerSeat {
    fn owner_seat<'a>(
        &'a self,
        _: litellm_app::auth::SeatOwner,
    ) -> BoxFuture<'a, Result<Arc<Principal>, litellm_app::auth::AuthError>> {
        Box::pin(std::future::ready(Ok(Arc::clone(&self.0))))
    }
}

fn owner_calls(
    w: &Ingesting,
    audit: &Arc<super::RecordedAudit>,
) -> litellm_app::resources::vector_store_admin::VectorStoreOwnerCalls<
    litellm_app::resources::vector_store_admin::PipelineOwnerCalls<crate::app::inference::rig::Api>,
> {
    litellm_app::resources::vector_store_admin::VectorStoreOwnerCalls::new(
        Arc::clone(&w.service),
        Arc::new(
            litellm_app::resources::vector_store_admin::PipelineOwnerCalls::new(
                Arc::clone(&w.stores),
                Arc::clone(&w.ingest),
            ),
        ),
        Arc::new(OwnerSeat(Arc::clone(&w.owner))),
        (
            Arc::clone(audit) as Arc<dyn litellm_ports::audit::AuditSink>,
            Arc::clone(&w.v.w.rig.svc.clock),
            Arc::new(litellm_app::UlidGen),
        ),
        tokio_util::task::TaskTracker::new(),
    )
}

fn notes_document() -> litellm_app::resources::vector_store_admin::IngestDocument {
    litellm_app::resources::vector_store_admin::IngestDocument {
        file: Some(json!({
            "filename": "notes.txt",
            "content": "aGVsbG8gc3RvcmU=",
            "content_type": "text/plain",
        })),
        ..Default::default()
    }
}

#[tokio::test]
async fn an_org_admin_ingests_into_a_store_as_its_owner_and_the_audit_row_names_the_document() {
    use litellm_domain::authz::{Role, RoleScope};
    bounded(async {
        let w = ingesting("ingest_as_owner", |_| {}).await;
        let audit = Arc::new(super::RecordedAudit::default());
        let calls = owner_calls(&w, &audit);
        let actor = super::actor_with(Role::OrgAdmin, RoleScope::Org(w.owner.org));
        let reply = calls
            .ingest(&actor, &w.store.id, notes_document())
            .await
            .unwrap();
        assert_eq!(reply.vector_store_id, w.store.id);
        assert_eq!(w.provider_files.received().len(), 2, "on both deployments");
        assert_eq!(locked(&w.v.stub.attached).len(), 1, "attached once");
        let files =
            w.v.vs
                .list_files(&w.owner, &w.store.id, None, 100)
                .await
                .unwrap();
        assert_eq!(files.data.len(), 1, "the owner sees the ingested file");
        assert_eq!(files.data[0].id, reply.file_id);
        let rows = locked(&audit.0).clone();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].action, "vector_store.ingested");
        assert_eq!(rows[0].target_id, w.store.id);
        assert_eq!(rows[0].org, Some(w.owner.org));
        assert_eq!(rows[0].details["file_id"], json!(reply.file_id));
        assert!(
            !rows[0].details.to_string().contains("aGVsbG8"),
            "the document is not in the audit row"
        );
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_administrator_outside_the_owners_scope_ingests_and_searches_nothing() {
    use litellm_app::admin::failure::AdminFailure;
    use litellm_app::resources::vector_store_admin::OwnerCallFailure;
    use litellm_domain::authz::{Role, RoleScope};
    bounded(async {
        let mut w = ingesting("ingest_foreign_admin", |_| {}).await;
        let other = w.v.w.other_team().await;
        let audit = Arc::new(super::RecordedAudit::default());
        let calls = owner_calls(&w, &audit);
        let actors = [
            (
                "an org admin of another organization",
                super::actor_with(
                    Role::OrgAdmin,
                    RoleScope::Org(litellm_domain::ids::OrgId::new(ulid::Ulid::new())),
                ),
            ),
            (
                "a team admin of another team",
                super::actor_with(Role::TeamAdmin, RoleScope::Team(other.team)),
            ),
            (
                "a member of the owner's team",
                super::actor_with(Role::Member, RoleScope::Team(w.owner.team)),
            ),
            (
                "a viewer of the owner's team",
                super::actor_with(Role::Viewer, RoleScope::Team(w.owner.team)),
            ),
            (
                "a platform viewer",
                super::actor_with(Role::PlatformViewer, RoleScope::Platform),
            ),
        ];
        for (who, actor) in &actors {
            let ingested = calls.ingest(actor, &w.store.id, notes_document()).await;
            assert!(
                matches!(
                    ingested,
                    Err(OwnerCallFailure::Admin(AdminFailure::Forbidden))
                ),
                "{who} ingests nothing: {ingested:?}"
            );
            let searched = calls
                .search(actor, &w.store.id, super::search_req(json!("q")))
                .await;
            assert!(
                matches!(
                    searched,
                    Err(OwnerCallFailure::Admin(AdminFailure::Forbidden))
                ),
                "{who} searches nothing: {searched:?}"
            );
        }
        let admin = super::actor_with(Role::OrgAdmin, RoleScope::Org(w.owner.org));
        let missing = calls
            .search(&admin, "not-an-id", super::search_req(json!("q")))
            .await;
        assert!(
            matches!(
                missing,
                Err(OwnerCallFailure::Admin(AdminFailure::Forbidden))
            ),
            "a store that does not exist is refused like one that is not the caller's: {missing:?}"
        );
        assert!(w.provider_files.received().is_empty(), "no file was stored");
        assert!(locked(&w.v.stub.attached).is_empty());
        assert!(locked(&w.v.stub.searches).is_empty());
        assert_eq!(super::search_operations(&w.v, w.owner.team).await, 0);
        assert!(
            locked(&audit.0).is_empty(),
            "a refused call leaves no audit row"
        );
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_team_admin_search_is_billed_to_the_owner_and_shows_files_and_scores_only() {
    use litellm_domain::authz::{Role, RoleScope};
    use litellm_protocol::vector_stores::SearchResponse;
    use litellm_protocol::{Extra, Nullable};
    bounded(async {
        let w = ingesting("search_as_owner", |_| {}).await;
        super::price_searches(&w.v).await;
        *locked(&w.v.stub.answer) = Some(SearchResponse {
            object: Some("vector_store.search_results.page".to_owned()),
            search_query: None,
            data: vec![super::hit(Nullable::Null), super::hit(Nullable::Null)],
            has_more: Some(true),
            next_page: Nullable::Null,
            extra: Extra::new(),
        });
        let audit = Arc::new(super::RecordedAudit::default());
        let calls = owner_calls(&w, &audit);
        let actor = super::actor_with(Role::TeamAdmin, RoleScope::Team(w.owner.team));
        assert_eq!(super::search_operations(&w.v, w.owner.team).await, 0);
        let found = calls
            .search(
                &actor,
                &w.store.id,
                super::search_req(json!(["secret q1", "q2"])),
            )
            .await
            .unwrap();
        assert_eq!(found.hits.len(), 2);
        assert_eq!(found.hits[0].filename.as_deref(), Some("doc.pdf"));
        assert_eq!(found.hits[0].score, Some(0.9));
        assert!(found.has_more);
        assert_eq!(
            locked(&w.v.stub.searches).len(),
            1,
            "the store was searched once"
        );
        assert_eq!(
            super::search_operations(&w.v, w.owner.team).await,
            1,
            "the search is an operation of the owner's team"
        );
        let rows = locked(&audit.0).clone();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].action, "vector_store.searched");
        assert_eq!(rows[0].details["queries"], json!(2));
        assert!(
            !rows[0].details.to_string().contains("secret q1"),
            "the text of a query is not in the audit row"
        );
        w.v.close().await;
    })
    .await;
}

mod http;
