//! `/admin/v1/license*`, `/licenses`, `/license-revocations`, `/deployment-identity` (design
//! §8.17.15; plan Task 29, D36, D45).

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::get;
use litellm_app::license::{
    GatedConfigEntry, ImportStatus, LicenseAdminFlows, LicenseSummary, LicenseView,
};
use litellm_domain::ids::{LicenseId, OrgId};
use litellm_domain::license::select::CandidateStatus;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, Page, json_body};
use super::{created, no_content, ok, path_id, query_param, shape};
use crate::session::PublicEdge;

const MAX_ENVELOPES: usize = 16;

pub fn router<Au, L>(auth: Au, service: Arc<L>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    L: LicenseAdminFlows,
{
    Router::new()
        .route("/admin/v1/license", get(view::<Au, L>))
        .route("/admin/v1/license/entitlements", get(entitlements::<Au, L>))
        .route(
            "/admin/v1/license/gated-configs",
            get(gated_configs::<Au, L>),
        )
        .route(
            "/admin/v1/licenses",
            get(list_licenses::<Au, L>).post(import_licenses::<Au, L>),
        )
        .route(
            "/admin/v1/licenses/{id}",
            get(get_license::<Au, L>).delete(remove_license::<Au, L>),
        )
        .route(
            "/admin/v1/license-revocations",
            get(revocations::<Au, L>).post(import_revocation::<Au, L>),
        )
        .route(
            "/admin/v1/deployment-identity",
            get(deployment_identity::<Au, L>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn candidate_status(status: CandidateStatus) -> &'static str {
    match status {
        CandidateStatus::Effective => "effective",
        CandidateStatus::Superseded => "superseded",
        CandidateStatus::PendingSrl => "pending_srl",
        CandidateStatus::NotYetValid => "not_yet_valid",
        CandidateStatus::InstallMismatch => "install_mismatch",
        CandidateStatus::Revoked => "revoked",
        CandidateStatus::Invalid => "invalid",
    }
}

fn summary_view(license: &LicenseSummary) -> LicenseSummaryView {
    LicenseSummaryView {
        id: license.id.to_string(),
        licensee_name: license.licensee_name.clone(),
        issued_at: license.issued_at.to_string(),
        not_before: license.not_before.to_string(),
        expires_at: license.expires_at.to_string(),
        features: license
            .features
            .iter()
            .map(|feature| (*feature).to_owned())
            .collect(),
        status: candidate_status(license.status).to_owned(),
    }
}

fn summary_json(license: &LicenseSummary) -> Value {
    shape(&summary_view(license))
}

fn view_json(view: &LicenseView) -> Value {
    let counts = |map: &std::collections::BTreeMap<&'static str, u64>| {
        map.iter()
            .map(|(feature, count)| ((*feature).to_owned(), *count))
            .collect()
    };
    shape(&LicenseStateView {
        state: view.state.name().to_owned(),
        effective: view.effective.as_ref().map(summary_view),
        features: view
            .features
            .iter()
            .map(|feature| feature.id().to_owned())
            .collect(),
        limits: LicenseLimitsView {
            max_users: view.limits.max_users.map(u64::from),
            max_orgs: view.limits.max_orgs.map(u64::from),
            max_teams: view.limits.max_teams.map(u64::from),
            max_idp_users: view.limits.max_idp_users.map(u64::from),
        },
        usage: view.usage.clone(),
        t_eval: view.t_eval.to_string(),
        expires_at: view.expires_at.map(|at| at.to_string()),
        grace_until: view.grace_until.map(|at| at.to_string()),
        rollback_detected_at: view.rollback_detected_at.map(|at| at.to_string()),
        blocked_by_feature: counts(&view.blocked_by_feature),
        skipped_by_feature: counts(&view.skipped_by_feature),
    })
}

fn gated_json(entry: &GatedConfigEntry) -> Value {
    shape(&GatedConfigView {
        feature_id: entry.feature.id().to_owned(),
        owner_org: entry.owner_org.map(|org| org.to_string()),
        object_kind: entry.object_kind.to_string(),
        object_id: entry.object_id.to_string(),
        summary: entry.summary.to_string(),
    })
}

async fn view<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let view = st.service.view(&caller.actor)?;
    Ok(ok(&view_json(&view)))
}

async fn entitlements<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let entitlements = st.service.entitlements(&caller.actor)?;
    Ok(ok(&shape(&LicenseEntitlementsReply(
        entitlements
            .into_iter()
            .map(|(feature, granted)| (feature.to_owned(), granted))
            .collect(),
    ))))
}

async fn gated_configs<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let entries = st.service.gated_configs(&caller.actor, org).await?;
    Ok(page.reply(
        entries,
        |entry| {
            format!(
                "{}/{}/{}",
                entry.object_kind,
                entry.object_id,
                entry.feature.id()
            )
        },
        gated_json,
    ))
}

async fn list_licenses<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let licenses = st.service.list(&caller.actor)?;
    Ok(page.reply(licenses, |license| license.id.to_string(), summary_json))
}

async fn get_license<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: LicenseId = path_id(&id)?;
    let licenses = st.service.list(&caller.actor)?;
    let license = licenses
        .iter()
        .find(|license| license.id == id)
        .ok_or_else(AdminError::not_found)?;
    Ok(ok(&summary_json(license)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = LicenseImportBody)]
pub(crate) struct ImportBody {
    envelopes: Vec<String>,
}

fn import_status(status: ImportStatus) -> &'static str {
    match status {
        ImportStatus::Inserted => "inserted",
        ImportStatus::Restored => "restored",
        ImportStatus::AlreadyImported => "already_imported",
    }
}

async fn import_licenses<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: ImportBody = json_body(&parts.headers, body).await?;
    if body.envelopes.is_empty() || body.envelopes.len() > MAX_ENVELOPES {
        return Err(AdminError::bad_request(
            "`envelopes` must hold 1 to 16 license or revocation envelopes",
        ));
    }
    let envelopes: Vec<Vec<u8>> = body.envelopes.into_iter().map(String::into_bytes).collect();
    let report = st.service.import(&caller.actor, &envelopes, &idem).await?;
    let licenses: Vec<LicenseImportItem> = report
        .licenses
        .iter()
        .map(|(id, status)| LicenseImportItem {
            id: id.to_string(),
            status: import_status(*status).to_owned(),
        })
        .collect();
    Ok(created(&shape(&LicenseImportReply {
        licenses,
        srl: report.srl,
    })))
}

async fn remove_license<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: LicenseId = path_id(&id)?;
    st.service.remove(&caller.actor, id).await?;
    Ok(no_content())
}

async fn revocations<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let srl = st.service.revocations(&caller.actor).await?;
    let srl = srl.map(|srl| RevocationListView {
        srl_id: srl.srl_id.clone(),
        sequence: srl.sequence,
        issued_at: srl.issued_at.to_string(),
        revoked: srl
            .revoked
            .iter()
            .map(|r| RevokedLicenseView {
                license_id: r.license_id.to_string(),
                revoked_at: r.revoked_at.to_string(),
                reason: Some(r.reason.clone()),
            })
            .collect(),
    });
    Ok(ok(&shape(&RevocationsReply { srl })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct RevocationBody {
    envelope: String,
}

async fn import_revocation<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: RevocationBody = json_body(&parts.headers, body).await?;
    let sequence = st
        .service
        .import_srl(&caller.actor, body.envelope.as_bytes())
        .await?;
    Ok(created(&shape(&RevocationImportReply { sequence })))
}

async fn deployment_identity<Au: AdminAuthority, L: LicenseAdminFlows>(
    State(st): State<Group<Au, L>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let install_id = st.service.install_id(&caller.actor).await?;
    Ok(ok(&shape(&DeploymentIdentityReply {
        install_id: install_id.to_string(),
    })))
}

/// A license as listed; `status` is `effective`, `superseded`, `pending_srl`, `not_yet_valid`,
/// `install_mismatch`, `revoked` or `invalid`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LicenseSummaryView {
    pub id: String,
    pub licensee_name: String,
    pub issued_at: String,
    pub not_before: String,
    pub expires_at: String,
    pub features: Vec<String>,
    pub status: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LicenseLimitsView {
    pub max_users: Option<u64>,
    pub max_orgs: Option<u64>,
    pub max_teams: Option<u64>,
    pub max_idp_users: Option<u64>,
}

/// `GET /admin/v1/license`: the license state, its limits and the usage counted against them.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LicenseStateView {
    pub state: String,
    pub effective: Option<LicenseSummaryView>,
    pub features: Vec<String>,
    pub limits: LicenseLimitsView,
    pub usage: std::collections::BTreeMap<String, u64>,
    pub t_eval: String,
    pub expires_at: Option<String>,
    pub grace_until: Option<String>,
    pub rollback_detected_at: Option<String>,
    pub blocked_by_feature: std::collections::BTreeMap<String, u64>,
    pub skipped_by_feature: std::collections::BTreeMap<String, u64>,
}

/// Each feature id and whether the license grants it.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LicenseEntitlementsReply(pub std::collections::BTreeMap<String, bool>);

/// A configured object that a missing license feature blocks.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GatedConfigView {
    pub feature_id: String,
    pub owner_org: Option<String>,
    pub object_kind: String,
    pub object_id: String,
    pub summary: String,
}

/// One envelope of an import and what became of it: `status` is `inserted`, `restored` or
/// `already_imported`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LicenseImportItem {
    pub id: String,
    pub status: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct LicenseImportReply {
    pub licenses: Vec<LicenseImportItem>,
    pub srl: Option<u64>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RevokedLicenseView {
    pub license_id: String,
    pub revoked_at: String,
    pub reason: Option<String>,
}

/// The signed revocation list that is in force.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RevocationListView {
    pub srl_id: String,
    pub sequence: u64,
    pub issued_at: String,
    pub revoked: Vec<RevokedLicenseView>,
}

/// `srl` is null while no list has been imported.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RevocationsReply {
    pub srl: Option<RevocationListView>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RevocationImportReply {
    pub sequence: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DeploymentIdentityReply {
    pub install_id: String,
}
