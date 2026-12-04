//! `/admin/v1/memories`, `/admin/v1/skills` and `/admin/v1/vector-stores` over the real use cases and
//! repositories of the sample rig, and the rows that no management route creates (a memory, a hosted
//! skill with its sealed archive, a managed vector store), for the samples of
//! `fixtures/admin/samples/platform-resources.toml`.
//!
//! The wiring is that of the production server (`p9_wiring.rs`): memory values and skill archives are
//! sealed under the team data key through the rig's key ring (`admin_collab`), and the vector store
//! routes run over a managed resource service of their own with the vector store deleters. The
//! vendor boundary of the vector stores is an empty provider registry and a credential resolver
//! that refuses: a seeded store has no binding, so deleting it moves the row through
//! `deleting` to `deleted` without a provider call, which is what the audit row of the route needs.
//!
//! The seeds seal with the data keys that `admin_collab::prepare` created, directly over the
//! envelope: the rig's configuration snapshot is not reachable from a seed, and a sealer only needs
//! it to create a missing data key.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Router;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream;
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::admin::{memories, skills, vector_stores};
use litellm_api_http::session::PublicEdge;
use litellm_app::auth::{OwnerSeats, Principal};
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::inference::rag::{IngestCall, IngestReply};
use litellm_app::platform::memory::MemoryAdmin;
use litellm_app::platform::skills::SkillAdmin;
use litellm_app::resources::vector_store_admin::{
    OwnerDataPlane, VectorStoreAdmin, VectorStoreOwnerCalls,
};
use litellm_app::resources::vector_stores::{
    VectorStoreFilesEndpoint, VectorStoreUpstream, VectorStores, VectorStoresEndpoint,
};
use litellm_app::resources::{BindingSealer, Deleters, ManagedResourceService, ResourcesConfig};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::Role;
use litellm_domain::ids::{MemoryId, OrgId, RequestId, SkillId, TeamId};
use litellm_domain::router::Timeouts;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::blobs::PgBlobStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::memories::PgMemoryRepo;
use litellm_infra_postgres::resources::PgResourceRepo;
use litellm_infra_postgres::skills::PgSkillRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::blob::{BlobError, BlobStore, ChunkSealer, SealFailure};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{ProviderPorts, ProviderRegistry, ResolvedCredentials};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use litellm_ports::tenancy::NewMembership;
use litellm_protocol::vector_stores::SearchRequest;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::task::TaskTracker;
use ulid::Ulid;

use super::admin_collab::{RigTeamSealer, SharedTeamSealer, ring, team_sealer};
use super::admin_identity::AdminRig;
use super::{Base, PASSWORD};

/// The account that owns the seeded vector store (a store always has an owner and a key).
const STORE_OWNER_EMAIL: &str = "closure-store-owner@example.test";
/// The owners of the stores that the ingest and the search sample.
const STORE_INGEST_OWNER_EMAIL: &str = "closure-store-ingest-owner@example.test";
const STORE_SEARCH_OWNER_EMAIL: &str = "closure-store-search-owner@example.test";

/// What the memory routes seal a value to: the tag of the use case, the organization and the row.
/// It is the same as `litellm_app::platform::memory::service::aad`, which is private to the crate.
const MEMORY_AAD_TAG: &[u8] = b"litellm.memory.v1";

/// A credential resolver for a deployment that is never called: a vector store of the samples has
/// no binding, so no provider call is made on its behalf.
struct NoProviderCredentials;

impl CredentialResolver for NoProviderCredentials {
    fn resolve<'a>(
        &'a self,
        _deployment: &'a DeploymentRow,
        _request_key: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(async {
            Err(AppError::Internal(
                "the sample vector stores have no provider binding",
            ))
        })
    }
}

/// The routes of the memories, the hosted skills and the managed vector stores.
pub(super) fn routes<Au: AdminAuthority>(
    base: &Base,
    snapshot: SnapshotHandle,
    seats: Arc<dyn OwnerSeats>,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let sealer: Arc<RigTeamSealer> = Arc::new(team_sealer(base, snapshot.clone()));
    let memory = memories::router(
        auth.clone(),
        Arc::new(MemoryAdmin::new(
            PgMemoryRepo::new(&base.pools),
            SharedTeamSealer(Arc::clone(&sealer)),
            UlidGen,
        )),
        edge.clone(),
    );
    let skill = skills::router(
        auth.clone(),
        Arc::new(SkillAdmin::new(
            PgSkillRepo::new(&base.pools),
            PgBlobStore::new(&base.pools, SharedTeamSealer(Arc::clone(&sealer))),
            UlidGen,
        )),
        edge.clone(),
    );
    memory.merge(skill).merge(vector_store_routes(
        base, snapshot, sealer, seats, auth, edge,
    ))
}

/// The vector store routes, built as `p9_wiring::vector_store_admin_routes` builds them.
fn vector_store_routes<Au: AdminAuthority>(
    base: &Base,
    snapshot: SnapshotHandle,
    sealer: Arc<RigTeamSealer>,
    seats: Arc<dyn OwnerSeats>,
    auth: Au,
    edge: PublicEdge,
) -> Router {
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let ids: Arc<dyn IdGen> = Arc::new(UlidGen);
    let upstream = Arc::new(VectorStoreUpstream::new(
        Arc::new(
            ProviderRegistry::new(Vec::<ProviderPorts>::new())
                .expect("an empty provider registry is valid"),
        ),
        Arc::new(NoProviderCredentials),
        Timeouts::default(),
    ));
    let store_endpoint = Arc::new(VectorStoresEndpoint::new(Arc::clone(&upstream)));
    let file_endpoint = Arc::new(VectorStoreFilesEndpoint::new(Arc::clone(&upstream)));
    let bindings: Arc<dyn BindingSealer> = sealer;
    let service = Arc::new(ManagedResourceService::new(
        Arc::new(PgResourceRepo::new(&base.pools)),
        bindings,
        snapshot,
        Arc::clone(&clock),
        Arc::clone(&ids),
        Deleters::default()
            .with(Arc::clone(&store_endpoint))
            .with(Arc::clone(&file_endpoint)),
        ResourcesConfig::default(),
    ));
    let stores = VectorStores::new(
        Arc::clone(&service),
        store_endpoint,
        file_endpoint,
        upstream,
        None,
    );
    let audit: Arc<dyn litellm_ports::audit::AuditSink> = Arc::new(PgAuditSink::new(&base.pools));
    let owner_routes = vector_stores::owner_router(
        auth.clone(),
        Arc::new(VectorStoreOwnerCalls::new(
            Arc::clone(&service),
            Arc::new(SampleDataPlane),
            seats,
            (audit, Arc::clone(&clock), Arc::clone(&ids)),
            TaskTracker::new(),
        )),
        edge.clone(),
    );
    vector_stores::router(
        auth,
        Arc::new(VectorStoreAdmin::new(
            service,
            Arc::new(stores),
            Arc::new(PgAuditSink::new(&base.pools)),
            clock,
            ids,
        )),
        edge,
    )
    .merge(owner_routes)
}

/// The data plane behind the sample owner routes. The vendor boundary (the embedder and the
/// provider's store) has no stub in this rig, so the data plane answers a fixed reply; what the
/// samples prove is the management side: the authorization at the owner's scope, the owner's real
/// seat from the rig's authenticator, and the audit row. Admission and billing of the forwarded
/// call are proven by `app::resources::vector_stores::rag_ingest` over the real pipeline.
struct SampleDataPlane;

impl OwnerDataPlane for SampleDataPlane {
    async fn ingest(
        &self,
        _seat: Arc<Principal>,
        _call: IngestCall,
        raw: Vec<u8>,
    ) -> Result<IngestReply, AppError> {
        let request: Value = serde_json::from_slice(&raw)
            .map_err(|_| AppError::Internal("the sample ingest request is not JSON"))?;
        let store = request["ingest_options"]["vector_store"]["vector_store_id"]
            .as_str()
            .ok_or(AppError::Internal("the sample ingest names no store"))?;
        Ok(IngestReply {
            id: RequestId::from_ulid(Ulid::new()),
            vector_store_id: store.to_owned(),
            file_id: "file-lgw_sample".to_owned(),
        })
    }

    async fn search(
        &self,
        _seat: Arc<Principal>,
        _store: String,
        _request: SearchRequest,
    ) -> Result<Value, AppError> {
        Ok(json!({
            "object": "vector_store.search_results.page",
            "data": [{"file_id": "file-lgw_sample", "filename": "notes.txt", "score": 0.9,
                      "content": [{"type": "text", "text": "chunk text"}]}],
            "has_more": false,
        }))
    }
}

/// Seals and opens under the stored team data keys of the rig with its key ring, without a
/// configuration snapshot: the data key must exist (`admin_collab::prepare` creates it).
struct StoredKeySealer {
    envelope: KeyRing,
    deks: PgTeamDekRepo,
}

impl StoredKeySealer {
    fn new(base: &Base) -> StoredKeySealer {
        StoredKeySealer {
            envelope: ring(),
            deks: PgTeamDekRepo::new(&base.pools),
        }
    }

    async fn data_key(&self, team: TeamId) -> Result<<KeyRing as Envelope>::DataKey, SealFailure> {
        let stored = self
            .deks
            .get(team)
            .await
            .map_err(|_| SealFailure::Failed)?
            .ok_or(SealFailure::Failed)?;
        self.envelope
            .unwrap_data_key(&stored.kek_id, &stored.wrapped_dek)
            .map_err(|_| SealFailure::StaleKek)
    }
}

impl ChunkSealer for StoredKeySealer {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let dek = self.data_key(team).await?;
            self.envelope
                .seal_with_data_key(&dek, aad, plain)
                .map_err(|_| SealFailure::Failed)
        })
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let dek = self.data_key(team).await?;
            self.envelope
                .open_with_data_key(&dek, aad, sealed)
                .map(|plain| plain.to_vec())
                .map_err(|_| SealFailure::Failed)
        })
    }
}

fn memory_aad(org: OrgId, id: MemoryId) -> Vec<u8> {
    let (org, id) = (org.ulid().to_bytes(), id.ulid().to_bytes());
    [MEMORY_AAD_TAG, org.as_slice(), id.as_slice()].concat()
}

/// The state a step of `platform-resources.toml` names with `seed`; `None` for any other name.
/// Each seed defines the variable its step uses as the id in its path.
pub(super) async fn seed(
    rig: &AdminRig,
    name: &str,
    vars: &mut BTreeMap<String, String>,
) -> Option<Result<(), String>> {
    Some(match name {
        "platform_memory_edit" => memory(rig, "closure-memory-edit", "res_memory_edit", vars).await,
        "platform_memory_remove" => {
            memory(rig, "closure-memory-remove", "res_memory_remove", vars).await
        }
        "platform_skill_remove" => {
            skill(rig, "closure-skill-remove", "res_skill_remove", vars).await
        }
        "platform_skill_visibility" => {
            skill(
                rig,
                "closure-skill-visibility",
                "res_skill_visibility",
                vars,
            )
            .await
        }
        "platform_vector_store" => {
            vector_store(rig, STORE_OWNER_EMAIL, "res_vector_store", vars).await
        }
        "platform_vector_store_ingest" => {
            vector_store(
                rig,
                STORE_INGEST_OWNER_EMAIL,
                "res_vector_store_ingest",
                vars,
            )
            .await
        }
        "platform_vector_store_search" => {
            vector_store(
                rig,
                STORE_SEARCH_OWNER_EMAIL,
                "res_vector_store_search",
                vars,
            )
            .await
        }
        _ => return None,
    })
}

/// A memory of the fixture team, its value sealed under the team data key as the memory use cases
/// seal it, at version 1.
async fn memory(
    rig: &AdminRig,
    key: &str,
    var: &str,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let (org, team) = (rig.base.org, rig.base.team);
    let id = MemoryId::new(Ulid::new());
    let sealed = StoredKeySealer::new(&rig.base)
        .seal(team, &memory_aad(org, id), b"a value the samples seal")
        .await
        .map_err(|error| format!("the memory value was not sealed: {error}"))?;
    sqlx::query!(
        "INSERT INTO memories (id, org_id, team_id, key, value_ciphertext, dek_team_id)
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(id.ulid()),
        to_uuid(org.ulid()),
        to_uuid(team.ulid()),
        key,
        sealed,
        to_uuid(team.ulid())
    )
    .execute(&rig.base.pool)
    .await
    .map_err(|error| error.to_string())?;
    vars.insert(var.to_owned(), id.to_string());
    Ok(())
}

/// A hosted skill of the fixture organization and team, private, with an archive stored sealed in
/// `blobs` as the blob store stores it.
async fn skill(
    rig: &AdminRig,
    name: &str,
    var: &str,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let (org, team) = (rig.base.org, rig.base.team);
    let id = SkillId::new(Ulid::new());
    let blobs = PgBlobStore::new(&rig.base.pools, StoredKeySealer::new(&rig.base));
    let body = stream::iter([Ok::<Bytes, BlobError>(Bytes::from_static(
        b"a skill archive the samples store",
    ))])
    .boxed();
    let archive = blobs
        .put(team, body, 1 << 20)
        .await
        .map_err(|error| format!("the skill archive was not stored: {error}"))?;
    let sha256: String = archive
        .sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let size = i64::try_from(archive.size).map_err(|error| error.to_string())?;
    sqlx::query!(
        "INSERT INTO skills (id, owner_org, name, team_id, display_title, description,
                             archive_blob_id, archive_sha256, archive_size)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
        to_uuid(id.ulid()),
        to_uuid(org.ulid()),
        name,
        to_uuid(team.ulid()),
        name,
        "a skill of the closure samples",
        to_uuid(archive.id.ulid()),
        sha256,
        size
    )
    .execute(&rig.base.pool)
    .await
    .map_err(|error| error.to_string())?;
    vars.insert(var.to_owned(), id.to_string());
    Ok(())
}

/// An `active` managed vector store of the fixture team, owned by a user of its own and created
/// with a key of that user, without a provider binding.
async fn vector_store(
    rig: &AdminRig,
    email: &str,
    var: &str,
    vars: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let (org, team) = (rig.base.org, rig.base.team);
    let owner = rig.base.user_with_password(email, PASSWORD).await;
    // The owner acts as itself when an administrator ingests or searches: the seat needs a
    // membership that covers the team.
    rig.base
        .tenancy
        .add_membership(
            &rig.base.root,
            NewMembership {
                user: owner,
                org,
                team: Some(team),
                project: None,
                role: Role::Member,
            },
        )
        .await
        .map_err(|error| error.to_string())?;
    let key = Ulid::new();
    let prefix = &key.to_string()[18..];
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id,
                               key_hash, key_prefix, issued_at)
         VALUES ($1, $1, $2, $3, 'active', $4, sha256(convert_to($1::uuid::text, 'UTF8')), $5, now())",
        to_uuid(key),
        to_uuid(org.ulid()),
        to_uuid(team.ulid()),
        to_uuid(owner.ulid()),
        prefix
    )
    .execute(&rig.base.pool)
    .await
    .map_err(|error| error.to_string())?;
    let id = format!("vs-lgw_{}", Ulid::new());
    sqlx::query!(
        "INSERT INTO managed_resources
           (id, internal_id, kind, team_id, owner_user_id, key_id, state)
         VALUES ($1, gen_random_uuid(), 'vector_store', $2, $3, $4, 'active')",
        id,
        to_uuid(team.ulid()),
        to_uuid(owner.ulid()),
        to_uuid(key)
    )
    .execute(&rig.base.pool)
    .await
    .map_err(|error| error.to_string())?;
    vars.insert(var.to_owned(), id);
    Ok(())
}
