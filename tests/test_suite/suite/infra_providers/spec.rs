use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use litellm_app::providers::attestation::alert_breached_attestations;
use litellm_domain::alerting::AlertType;
use litellm_domain::cost::bound::{Unboundable, UpperBound, apply_estimate_margin};
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::meter::{Meter, OutputUnit};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId};
use litellm_domain::money::Quantity;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_infra_providers_compat::appended::AppendedSpecs;
use litellm_infra_providers_compat::bound::{CapTrust, SpecCostBound};
use litellm_infra_providers_compat::params::{
    ContentRefused, ParamReport, apply, apply_content, to_upstream_json,
};
use litellm_infra_providers_compat::quirks::{CompatQuirks, QuirkRegistry};
use litellm_infra_providers_compat::spec::{
    BaseUrlMissing, ContentMode, KnownIds, OverrideRefused, ProviderSpec, RuleOverlap, SpecError,
    SpecProtocol, ValidatedSpec, spec_hash,
};
use litellm_infra_providers_compat::validate::{SpecSet, validate, validate_appended};
use litellm_infra_tokenizer::builtin_names;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    CostBoundProvider, DeploymentView, FrozenBody, FrozenRequest, ParamMatrix, PriceLookup,
    Protocol, ProtocolSet, ProviderId, ProviderRegistry, UnsupportedParam,
};
use litellm_ports::spec_attestation::ServedSpecs;
use litellm_protocol::chat;
use rust_decimal::Decimal;
use ulid::Ulid;
use url::Url;

const BASE: &str = r#"
schema_version = 1
id = "acme_ai"
family = "compat_config"
trust = "unverified"

[endpoint]
base_url = "https://api.acme.test/v1"
base_url_override = "deployment"

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[params.chat]
output_cap = "max_tokens"
supported = ["temperature", "top_p", "max_tokens", "stop", "stream", "stream_options", "n", "user", "seed"]
renames = { max_completion_tokens = "max_tokens" }
clamps = { temperature = { min = 0.0, max = 1.99 } }

[usage]
source = "upstream"
mapping = "openai_chat"

[settlement]
proven_zero = [400, 401, 429]

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
"#;

const TOKENIZERS: &[&str] = &["o200k_base"];

static NO_QUIRKS: QuirkRegistry = phf::phf_map! {};

struct ChatOnly;

impl CompatQuirks for ChatOnly {
    fn id(&self) -> &'static str {
        "chat_only"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }
}

static CHAT_ONLY: ChatOnly = ChatOnly;

static ONE_QUIRK: QuirkRegistry = phf::phf_map! {
    "chat_only" => &CHAT_ONLY,
};

fn edited(edits: &[(&str, &str)]) -> String {
    edits.iter().fold(BASE.to_owned(), |text, (from, to)| {
        assert!(text.contains(from), "fixture lacks {from:?}");
        text.replacen(from, to, 1)
    })
}

fn appended(extra: &str) -> String {
    format!("{BASE}\n{extra}")
}

fn check(text: &str) -> Result<ValidatedSpec, Vec<SpecError>> {
    check_with(text, &KnownIds::default(), &NO_QUIRKS)
}

fn check_with(
    text: &str,
    known: &KnownIds,
    quirks: &QuirkRegistry,
) -> Result<ValidatedSpec, Vec<SpecError>> {
    let spec = ProviderSpec::from_toml(text).map_err(|e| vec![e])?;
    validate(spec, known, TOKENIZERS, quirks)
}

fn rejects(text: &str, expected: SpecError) {
    let errors = check(text).expect_err("spec must be rejected");
    assert!(
        errors.contains(&expected),
        "expected {expected:?} among {errors:?}"
    );
}

fn valid(text: &str) -> ValidatedSpec {
    check(text).unwrap()
}

#[test]
fn base_fixture_is_valid() {
    let spec = valid(BASE);
    assert_eq!(spec.spec().id, "acme_ai");
    assert!(!spec.unboundable());
    assert!(spec.overlaps().is_empty());
}

#[test]
fn validate_rules_each_reject() {
    // 1 structure
    assert!(matches!(
        ProviderSpec::from_toml(&appended("colour = \"red\"")).unwrap_err(),
        SpecError::Parse(_)
    ));
    rejects(
        &edited(&[("schema_version = 1", "schema_version = 2")]),
        SpecError::UnsupportedSchemaVersion(2),
    );
    rejects(
        &edited(&[("id = \"acme_ai\"", "id = \"Acme\"")]),
        SpecError::InvalidId("Acme".to_owned()),
    );
    let known = KnownIds::new(["acme".to_owned()]);
    let errors = check_with(
        &edited(&[("trust = ", "aliases = [\"acme\"]\ntrust = ")]),
        &known,
        &NO_QUIRKS,
    )
    .err()
    .unwrap();
    assert!(errors.contains(&SpecError::IdConflict("acme".to_owned())));
    // 2 url
    rejects(
        &edited(&[("https://api.acme.test", "http://api.acme.test")]),
        SpecError::InsecureBaseUrl,
    );
    rejects(
        &edited(&[(
            "base_url_override = \"deployment\"",
            "base_url_override = \"deployment\"\nallow_private_network = true",
        )]),
        SpecError::PrivateNetworkNotAllowed,
    );
    rejects(
        &edited(&[(
            "base_url_override = \"deployment\"",
            "base_url_override = \"deployment\"\npaths = { chat = \"/{model}/chat\" }",
        )]),
        SpecError::Placeholder("endpoint.paths.chat".to_owned()),
    );
    // 3 auth
    rejects(
        &edited(&[(
            "format = \"Bearer {key}\"",
            "format = \"Bearer {key}\"\nstatic_headers = { authorization = \"x\" }",
        )]),
        SpecError::ForbiddenStaticHeader("authorization".to_owned()),
    );
    rejects(
        &edited(&[(
            "format = \"Bearer {key}\"",
            "format = \"Bearer {key}\"\nstatic_headers = { authorization = \"x\" }",
        )]),
        SpecError::DuplicateHeader("authorization".to_owned()),
    );
    rejects(
        &edited(&[(
            "format = \"Bearer {key}\"",
            "format = \"Bearer {key}\"\nstatic_headers = { X-Source = \"sk-Zx81QwErT5yUiOp0AsDf9Gh\" }",
        )]),
        SpecError::SecretLikeValue("auth.static_headers.X-Source".to_owned()),
    );
    // 4 params
    rejects(
        &edited(&[(
            "renames = { max_completion_tokens = \"max_tokens\" }",
            "renames = { n = \"candidate_count\" }",
        )]),
        SpecError::NWouldBeDropped {
            protocol: SpecProtocol::Chat,
            position: "renames",
        },
    );
    rejects(
        &edited(&[("\"user\", \"seed\"]", "\"user\", \"colour\"]")]),
        SpecError::UnknownParam {
            protocol: SpecProtocol::Chat,
            name: "colour".to_owned(),
        },
    );
    rejects(
        &edited(&[(
            "renames = { max_completion_tokens = \"max_tokens\" }",
            "renames = { max_completion_tokens = \"max_tokens\", logprobs = \"max_tokens\" }",
        )]),
        SpecError::RenameConflict {
            protocol: SpecProtocol::Chat,
            name: "max_tokens".to_owned(),
        },
    );
    rejects(
        &edited(&[(
            "output_cap = \"max_tokens\"",
            "output_cap = \"max_output_tokens\"",
        )]),
        SpecError::OutputCapUnsupported {
            protocol: SpecProtocol::Chat,
        },
    );
    // 5 usage
    rejects(
        &edited(&[("mapping = \"openai_chat\"", "mapping = \"acme\"")]),
        SpecError::UnknownUsageMapping("acme".to_owned()),
    );
    rejects(
        &edited(&[("source = \"upstream\"", "source = \"estimated\"")]),
        SpecError::EstimatedWithStreamUsage {
            protocol: SpecProtocol::Chat,
        },
    );
    // 6 errors
    rejects(
        &appended("[[errors.rules]]\nstatus = 400\nclass = \"Teapot\""),
        SpecError::UnknownErrorClass("Teapot".to_owned()),
    );
    rejects(
        &appended(
            "[[errors.rules]]\nstatus = 400\nbody_contains = \"context_length\"\nclass = \"ContextWindow\"\n\
             [[errors.rules]]\nstatus = 400\nbody_contains = \"context_length\"\nclass = \"BadRequest\"",
        ),
        SpecError::DuplicateErrorRule {
            status: 400,
            body_contains: Some("context_length".to_owned()),
        },
    );
    // 7 settlement
    rejects(
        &edited(&[("proven_zero = [400, 401, 429]", "proven_zero = [400, 408]")]),
        SpecError::ProvenZeroMayHaveRun(408),
    );
    rejects(
        &edited(&[("proven_zero = [400, 401, 429]", "proven_zero = [400, 500]")]),
        SpecError::ProvenZeroNot4xx(500),
    );
    rejects(
        &edited(&[(
            "proven_zero = [400, 401, 429]",
            "proven_zero = [400]\nproven_zero_5xx = [503]",
        )]),
        SpecError::ProvenZero5xxWithoutEvidence,
    );
    // 8 cost bound
    rejects(
        &edited(&[("input = \"context_window\"", "input = \"count_tokens\"")]),
        SpecError::CountTokensPathMissing,
    );
    rejects(
        &edited(&[(
            "input = \"context_window\"",
            "input = \"tokenizer:cl100k_base\"",
        )]),
        SpecError::UnknownTokenizer("cl100k_base".to_owned()),
    );
    // 9 quirks
    rejects(
        &edited(&[("trust = ", "quirks = \"chat_only\"\ntrust = ")]),
        SpecError::QuirksForbidden,
    );
    rejects(
        &edited(&[("family = \"compat_config\"", "family = \"compat_quirks\"")]),
        SpecError::QuirksMissing,
    );
    // 10 model rules
    rejects(
        &appended("[[protocols.model_rules]]\nmatch = \"acme-[\"\nendpoints = [\"chat\"]"),
        SpecError::InvalidGlob("acme-[".to_owned()),
    );
}

#[test]
fn unregistered_quirk_id_rejected() {
    let text = edited(&[
        ("family = \"compat_config\"", "family = \"compat_quirks\""),
        ("trust = ", "quirks = \"x\"\ntrust = "),
    ]);
    let errors = check_with(&text, &KnownIds::default(), &NO_QUIRKS)
        .err()
        .unwrap();
    assert_eq!(errors, vec![SpecError::UnregisteredQuirk("x".to_owned())]);

    let registered = edited(&[
        ("family = \"compat_config\"", "family = \"compat_quirks\""),
        ("trust = ", "quirks = \"chat_only\"\ntrust = "),
    ]);
    assert!(check_with(&registered, &KnownIds::default(), &ONE_QUIRK).is_ok());
    let uncovered = format!("{registered}\n[protocols.embeddings]\nmax_batch = 16");
    let errors = check_with(&uncovered, &KnownIds::default(), &ONE_QUIRK)
        .err()
        .unwrap();
    assert_eq!(
        errors,
        vec![SpecError::QuirkProtocolsUncovered {
            quirk: "chat_only".to_owned(),
            protocol: SpecProtocol::Embeddings,
        }]
    );
}

#[test]
fn spec_hash_is_stable_over_canonical_toml() {
    let reordered = r#"
# the same spec, keys reordered, defaults spelled out, comments added
id = "acme_ai"
schema_version = 1
trust = "unverified"
family = "compat_config"
aliases = []

[usage]
mapping = "openai_chat"
source = "upstream"

[cost_bound]
tool_schema_overhead = "context_window"
image_input = "unbounded"
default_output_cap = "catalog"
output_cap_enforced = true
input = "context_window"

[settlement]
proven_zero = [429, 401, 400]

[params.chat]
output_cap = "max_tokens"
clamps = { temperature = { max = 1.99, min = 0.0 } }
renames = { max_completion_tokens = "max_tokens" }
supported = ["seed", "user", "n", "stream_options", "stream", "stop", "max_tokens", "top_p", "temperature"]

[protocols.chat]
stream_usage = "stream_options"
stream = true

[auth]
format = "Bearer {key}"
header = "Authorization"
kind = "header"

[endpoint]
base_url_override = "deployment"
base_url = "https://api.acme.test/v1"
"#;
    let base = valid(BASE);
    let same = valid(reordered);
    assert_eq!(base.hash(), same.hash());
    let canonical = base.spec().canonical_toml().unwrap();
    assert_eq!(base.hash(), spec_hash(&canonical));
    let changed = valid(&edited(&[("max = 1.99", "max = 1.5")]));
    assert_ne!(base.hash(), changed.hash());
}

#[test]
fn model_rules_last_match_wins_with_overlap_report() {
    let text = appended(
        r#"
[protocols.messages]
stream = true

[params.messages]
supported = ["max_tokens", "stream"]

[[protocols.model_rules]]
match = "acme-*"
endpoints = ["chat"]

[[protocols.model_rules]]
match = "acme-claude-*"
endpoints = ["messages"]

[[params.chat.model_rules]]
match = "acme-*"
remove = ["temperature"]

[[params.chat.model_rules]]
match = "acme-reasoner-*"
add = ["temperature"]
"#,
    );
    let spec = valid(&text);
    let chat = ProtocolSet::EMPTY.with(Protocol::Chat);
    let messages = ProtocolSet::EMPTY.with(Protocol::Messages);
    assert_eq!(spec.endpoints_for("acme-claude-3"), messages);
    assert_eq!(spec.endpoints_for("acme-small"), chat);
    assert_eq!(spec.endpoints_for("other"), chat.with(Protocol::Messages));
    assert_eq!(
        spec.overlaps(),
        [
            RuleOverlap {
                section: "protocols.model_rules".to_owned(),
                earlier: "acme-*".to_owned(),
                later: "acme-claude-*".to_owned(),
            },
            RuleOverlap {
                section: "params.chat.model_rules".to_owned(),
                earlier: "acme-*".to_owned(),
                later: "acme-reasoner-*".to_owned(),
            },
        ]
    );
    let d = DeploymentParams::default();
    let supports = |model: &str| {
        spec.param_matrix(
            SpecProtocol::Chat,
            model,
            &d,
            litellm_ports::provider::ModelFlags::default(),
        )
        .supported
        .contains("temperature")
    };
    assert!(!supports("acme-small"));
    assert!(supports("acme-reasoner-1"));
    assert!(supports("other"));
}

fn chat_request(body: &str) -> chat::Request {
    serde_json::from_str(body).unwrap()
}

fn apply_chat(
    spec: &ValidatedSpec,
    req: &mut chat::Request,
    d: &DeploymentParams,
    matrix: &ParamMatrix,
    policy: UnsupportedPolicy,
) -> Result<ParamReport, UnsupportedParam> {
    apply(
        spec,
        "acme-small",
        req,
        d,
        matrix,
        policy,
        litellm_ports::provider::ModelFlags::default(),
    )
}

fn full_matrix(spec: &ValidatedSpec, d: &DeploymentParams) -> ParamMatrix {
    spec.param_matrix(
        SpecProtocol::Chat,
        "acme-small",
        d,
        litellm_ports::provider::ModelFlags::default(),
    )
}

#[test]
fn params_apply_rename_clamp_fixed() {
    let spec = valid(&edited(&[(
        "clamps = { temperature = { min = 0.0, max = 1.99 } }",
        "clamps = { temperature = { min = 0.0, max = 1.99 }, top_p = { max = 0.5, when = \"n > 1\" } }\nfixed = { store = false }",
    )]));
    let d = DeploymentParams::default();
    let matrix = full_matrix(&spec, &d);
    let mut req = chat_request(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "max_completion_tokens":100,"temperature":3.5,"top_p":0.9,"store":true}"#,
    );
    let report = apply_chat(&spec, &mut req, &d, &matrix, UnsupportedPolicy::Reject).unwrap();
    assert_eq!(
        report,
        ParamReport {
            renamed: vec![("max_completion_tokens".to_owned(), "max_tokens".to_owned())],
            clamped: vec!["temperature".to_owned()],
            fixed: vec!["store".to_owned()],
            dropped: Vec::new(),
        }
    );
    assert_eq!(req.temperature, Some(1.99));
    assert_eq!(
        req.top_p,
        Some(0.9),
        "the top_p clamp only applies when n > 1"
    );
    let body: serde_json::Value =
        serde_json::from_slice(&to_upstream_json(&req, &report).unwrap()).unwrap();
    assert_eq!(body["max_tokens"], 100);
    assert!(body.get("max_completion_tokens").is_none());
    assert_eq!(body["store"], false);
    assert_eq!(body["messages"][0]["content"], "hi");

    let mut n_two = chat_request(r#"{"model":"m","messages":[],"top_p":0.9,"n":2}"#);
    let report = apply_chat(&spec, &mut n_two, &d, &matrix, UnsupportedPolicy::Reject).unwrap();
    assert_eq!(n_two.top_p, Some(0.5));
    assert!(report.clamped.contains(&"top_p".to_owned()));

    let mut within = chat_request(r#"{"model":"m","messages":[],"temperature":1.99}"#);
    let report = apply_chat(&spec, &mut within, &d, &matrix, UnsupportedPolicy::Reject).unwrap();
    assert!(
        report.clamped.is_empty(),
        "a value at the bound is untouched"
    );

    let mut both =
        chat_request(r#"{"model":"m","messages":[],"max_tokens":5,"max_completion_tokens":7}"#);
    let report = apply_chat(&spec, &mut both, &d, &matrix, UnsupportedPolicy::Reject).unwrap();
    assert_eq!(report.dropped, vec!["max_tokens".to_owned()]);
    let body: serde_json::Value =
        serde_json::from_slice(&to_upstream_json(&both, &report).unwrap()).unwrap();
    assert_eq!(body["max_tokens"], 7);
}

#[test]
fn params_apply_drops_or_rejects_unsupported() {
    let spec = valid(BASE);
    let d = DeploymentParams::default();
    let matrix = full_matrix(&spec, &d);
    let body = r#"{"model":"m","messages":[],"logprobs":true,"foo":{"x":1},"temperature":0.5}"#;
    let mut dropped = chat_request(body);
    let report = apply_chat(&spec, &mut dropped, &d, &matrix, UnsupportedPolicy::Drop).unwrap();
    assert_eq!(
        report.dropped,
        vec!["logprobs".to_owned(), "foo".to_owned()]
    );
    assert_eq!(dropped.logprobs, None);
    assert!(dropped.extra.is_empty());
    assert_eq!(dropped.temperature, Some(0.5));

    let mut rejected = chat_request(body);
    assert_eq!(
        apply_chat(&spec, &mut rejected, &d, &matrix, UnsupportedPolicy::Reject),
        Err(UnsupportedParam {
            name: "logprobs".to_owned()
        })
    );

    let narrowed = DeploymentParams {
        params_remove: BTreeSet::from(["n".to_owned()]),
        ..DeploymentParams::default()
    };
    let mut n = chat_request(r#"{"model":"m","messages":[],"n":3}"#);
    assert_eq!(
        apply_chat(
            &spec,
            &mut n,
            &narrowed,
            &full_matrix(&spec, &narrowed),
            UnsupportedPolicy::Drop
        ),
        Err(UnsupportedParam {
            name: "n".to_owned()
        }),
        "n is never dropped"
    );
}

#[test]
fn deployment_may_only_narrow() {
    let spec = valid(BASE);
    let narrowed = DeploymentParams {
        params_remove: BTreeSet::from(["temperature".to_owned()]),
        ..DeploymentParams::default()
    };
    assert!(
        !full_matrix(&spec, &narrowed)
            .supported
            .contains("temperature")
    );
    let body = r#"{"model":"m","messages":[],"temperature":0.5}"#;
    let mut req = chat_request(body);
    let report = apply_chat(
        &spec,
        &mut req,
        &narrowed,
        &full_matrix(&spec, &DeploymentParams::default()),
        UnsupportedPolicy::Drop,
    )
    .unwrap();
    assert_eq!(report.dropped, vec!["temperature".to_owned()]);
    assert_eq!(req.temperature, None);

    let d = DeploymentParams::default();
    let mut widened = full_matrix(&spec, &d);
    widened.supported.insert("logprobs".to_owned());
    let mut req = chat_request(r#"{"model":"m","messages":[],"logprobs":true}"#);
    assert_eq!(
        apply_chat(&spec, &mut req, &d, &widened, UnsupportedPolicy::Reject),
        Err(UnsupportedParam {
            name: "logprobs".to_owned()
        }),
        "a matrix wider than the spec does not widen it"
    );

    let other = Url::parse("https://eu.acme.test/v1").unwrap();
    assert_eq!(spec.base_url(&other), Ok(&other));
    let pinned = valid(&edited(&[(
        "base_url_override = \"deployment\"",
        "base_url_override = \"never\"",
    )]));
    assert_eq!(pinned.base_url(&other), Err(OverrideRefused));
    let own = Url::parse("https://api.acme.test/v1").unwrap();
    assert_eq!(pinned.base_url(&own).map(Url::as_str), Ok(own.as_str()));
}

const MODEL: &str = "deepseek/deepseek-chat";
/// A model the catalog marks `supports_reasoning`.
const REASONER: &str = "deepseek/deepseek-reasoner";

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

fn entry_of(model: &str) -> Option<Arc<CatalogEntry>> {
    catalog().entry(model).cloned().map(Arc::new)
}

fn catalog_entry() -> Arc<CatalogEntry> {
    entry_of(MODEL).unwrap()
}

struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(
        &self,
        _version: &PriceVersion,
        _provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        entry_of(model)
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-03T02:00:00Z".parse().unwrap()
    }
}

fn price_version() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn row() -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: "acme_ai".to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse("https://api.acme.test/v1").unwrap(),
        },
        upstream_model: MODEL.to_owned(),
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

struct Frozen {
    model: &'static str,
    body: Option<FrozenBody>,
    max_tokens: Option<u64>,
    input_tokens: Option<u64>,
    n: u32,
    images: u32,
    tool_schema_bytes: u64,
}

impl Default for Frozen {
    fn default() -> Frozen {
        Frozen {
            model: MODEL,
            body: None,
            max_tokens: None,
            input_tokens: None,
            n: 1,
            images: 0,
            tool_schema_bytes: 0,
        }
    }
}

fn frozen(f: Frozen) -> FrozenRequest {
    let body = f.body.unwrap_or_else(|| {
        let mut req = chat_request(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#);
        req.max_tokens = f.max_tokens;
        FrozenBody::Chat(req)
    });
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body,
        raw: Bytes::new(),
        input_tokens: f.input_tokens,
        n: f.n,
        has_images: f.images > 0,
        image_count: f.images,
        tool_schema_bytes: f.tool_schema_bytes,
        streaming: false,
    }
}

fn bound_of(text: &str, f: Frozen) -> Result<UpperBound, Unboundable> {
    bound_with(valid(text), f)
}

fn bound_with(spec: ValidatedSpec, f: Frozen) -> Result<UpperBound, Unboundable> {
    bound_by(&cost_bound(Arc::new(spec)), f)
}

fn cost_bound(spec: Arc<ValidatedSpec>) -> SpecCostBound {
    SpecCostBound::new(spec, Arc::new(RealCatalog), Arc::new(FixedClock), 100)
}

fn bound_by(bound: &SpecCostBound, f: Frozen) -> Result<UpperBound, Unboundable> {
    let row = DeploymentRow {
        upstream_model: f.model.to_owned(),
        ..row()
    };
    let base = Url::parse("https://api.acme.test/v1").unwrap();
    let provider = BTreeMap::new();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &provider,
        flags: None,
    };
    bound.bound(&view, &frozen(f), &price_version())
}

fn input_of(bound: &UpperBound) -> Quantity {
    bound.units[&Meter::TEXT_INPUT]
}

fn output_of(bound: &UpperBound) -> Decimal {
    bound
        .units
        .iter()
        .filter(|(meter, _)| {
            matches!(
                meter,
                Meter::Output(OutputUnit::Token(_) | OutputUnit::ReasoningToken)
            )
        })
        .map(|(_, q)| q.value())
        .sum()
}

#[test]
fn spec_cost_bound_injects_default_output_cap() {
    let caps = catalog_entry().capabilities.clone();
    let max_out = caps.max_output_tokens.unwrap();
    let max_in = caps.max_input_tokens.unwrap();

    let defaulted = bound_of(
        BASE,
        Frozen {
            n: 2,
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(output_of(&defaulted), Decimal::from(max_out * 2));
    assert_eq!(input_of(&defaulted), Quantity::from_u64(max_in));
    assert!(defaulted.amount.amount() > Decimal::ZERO);

    let client = bound_of(
        BASE,
        Frozen {
            max_tokens: Some(100),
            n: 3,
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(output_of(&client), Decimal::from(300));

    let over = bound_of(
        BASE,
        Frozen {
            max_tokens: Some(max_out + 1),
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(
        output_of(&over),
        Decimal::from(max_out),
        "the cap never exceeds the model's"
    );

    let at = bound_of(
        BASE,
        Frozen {
            max_tokens: Some(max_out),
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(output_of(&at), Decimal::from(max_out));

    let fixed_default = edited(&[(
        "default_output_cap = \"catalog\"",
        "default_output_cap = 50",
    )]);
    let fixed = bound_of(
        &fixed_default,
        Frozen {
            n: 2,
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(output_of(&fixed), Decimal::from(100));

    assert_eq!(
        bound_of(
            BASE,
            Frozen {
                n: 0,
                ..Frozen::default()
            }
        ),
        Err(Unboundable {
            unit: "output_text",
            reason: "invalid_n"
        })
    );
}

#[test]
fn spec_cost_bound_input_sources() {
    let tokenizer = edited(&[(
        "input = \"context_window\"",
        "input = \"tokenizer:o200k_base\"",
    )]);
    let counted = bound_of(
        &tokenizer,
        Frozen {
            input_tokens: Some(1000),
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(input_of(&counted), Quantity::from_u64(1000));

    let max_in = catalog_entry().capabilities.max_input_tokens.unwrap();
    let with_tools = bound_of(
        &tokenizer,
        Frozen {
            input_tokens: Some(1000),
            tool_schema_bytes: 1,
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(
        input_of(&with_tools),
        Quantity::from_u64(max_in),
        "tool schemas fall back to the context window"
    );

    let count_tokens = edited(&[
        ("input = \"context_window\"", "input = \"count_tokens\""),
        (
            "base_url_override = \"deployment\"",
            "base_url_override = \"deployment\"\npaths = { count_tokens = \"/tokenize\" }",
        ),
    ]);
    let estimated = bound_of(
        &count_tokens,
        Frozen {
            input_tokens: Some(1001),
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(
        input_of(&estimated),
        Quantity::from_u64(apply_estimate_margin(1001, 100).unwrap())
    );
    assert_eq!(input_of(&estimated), Quantity::from_u64(1102));
}

#[test]
fn image_unbounded_rejects() {
    assert_eq!(
        bound_of(
            BASE,
            Frozen {
                images: 1,
                ..Frozen::default()
            }
        ),
        Err(Unboundable {
            unit: "image_in",
            reason: "unbounded"
        })
    );
    let per_image = edited(&[
        (
            "image_input = \"unbounded\"",
            "image_input = \"per_image_tokens:85\"",
        ),
        (
            "input = \"context_window\"",
            "input = \"tokenizer:o200k_base\"",
        ),
    ]);
    let bound = bound_of(
        &per_image,
        Frozen {
            input_tokens: Some(1000),
            images: 2,
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(input_of(&bound), Quantity::from_u64(1170));
}

#[test]
fn an_appended_unverified_spec_declaring_an_enforced_cap_is_unboundable() {
    let spec = validate_appended(
        ProviderSpec::from_toml(BASE).unwrap(),
        &KnownIds::default(),
        TOKENIZERS,
        &NO_QUIRKS,
    )
    .unwrap();
    assert!(spec.unboundable());
    assert_eq!(
        bound_with(spec, Frozen::default()),
        Err(Unboundable {
            unit: "output_text",
            reason: "output_cap_not_enforced"
        })
    );
}

#[test]
fn unenforced_output_cap_is_unboundable() {
    let text = edited(&[("output_cap_enforced = true", "output_cap_enforced = false")]);
    assert!(valid(&text).unboundable());
    assert_eq!(
        bound_of(&text, Frozen::default()),
        Err(Unboundable {
            unit: "output_text",
            reason: "output_cap_not_enforced"
        })
    );
}

#[test]
fn cap_config_that_removes_or_raises_it_is_rejected() {
    let chat = SpecProtocol::Chat;
    rejects(
        &appended(
            "[[params.chat.model_rules]]\nmatch = \"acme-*\"\nremove = [\"max_completion_tokens\"]",
        ),
        SpecError::CapRemoved {
            protocol: chat,
            name: "max_completion_tokens".to_owned(),
        },
    );
    rejects(
        &edited(&[(
            "clamps = { temperature = { min = 0.0, max = 1.99 } }",
            "clamps = { temperature = { min = 0.0, max = 1.99 } }\nfixed = { max_tokens = 10 }",
        )]),
        SpecError::CapRaised {
            protocol: chat,
            name: "max_tokens".to_owned(),
            position: "fixed",
        },
    );
    rejects(
        &edited(&[(
            "clamps = { temperature = { min = 0.0, max = 1.99 } }",
            "clamps = { max_completion_tokens = { min = 1 } }",
        )]),
        SpecError::CapRaised {
            protocol: chat,
            name: "max_completion_tokens".to_owned(),
            position: "clamps",
        },
    );
    rejects(
        &edited(&[(
            "renames = { max_completion_tokens = \"max_tokens\" }",
            "renames = { user = \"max_tokens\" }",
        )]),
        SpecError::CapRaised {
            protocol: chat,
            name: "user".to_owned(),
            position: "renames",
        },
    );
    rejects(
        &edited(&[
            ("renames = { max_completion_tokens = \"max_tokens\" }", ""),
            (
                "\"user\", \"seed\"]",
                "\"user\", \"seed\", \"max_completion_tokens\"]",
            ),
        ]),
        SpecError::UnrenamedCapAlias {
            protocol: chat,
            name: "max_completion_tokens".to_owned(),
        },
    );
    rejects(
        &edited(&[(
            "renames = { max_completion_tokens = \"max_tokens\" }",
            "renames = { max_completion_tokens = \"max_output\" }",
        )]),
        SpecError::UnrenamedCapAlias {
            protocol: chat,
            name: "max_completion_tokens".to_owned(),
        },
    );
    rejects(
        &edited(&[("output_cap = \"max_tokens\"\n", "")]),
        SpecError::OutputCapUnsupported { protocol: chat },
    );
    rejects(
        &edited(&[(
            "clamps = { temperature = { min = 0.0, max = 1.99 } }",
            "clamps = { max_tokens = { max = 100 } }",
        )]),
        SpecError::ClampOnLimit {
            protocol: chat,
            name: "max_tokens".to_owned(),
        },
    );
    let spec = valid(BASE);
    let narrowed = DeploymentParams {
        params_remove: BTreeSet::from(["max_completion_tokens".to_owned(), "seed".to_owned()]),
        ..DeploymentParams::default()
    };
    assert_eq!(
        spec.deployment_errors(&narrowed),
        vec![SpecError::CapRemoved {
            protocol: chat,
            name: "max_completion_tokens".to_owned(),
        }]
    );
}

#[test]
fn a_clamp_on_a_limit_parameter_is_refused_at_spec_load() {
    for name in ["max_tokens", "max_completion_tokens", "n", "top_logprobs"] {
        let clamp = format!("clamps = {{ {name} = {{ max = 4 }} }}");
        rejects(
            &edited(&[(
                "clamps = { temperature = { min = 0.0, max = 1.99 } }",
                clamp.as_str(),
            )]),
            SpecError::ClampOnLimit {
                protocol: SpecProtocol::Chat,
                name: name.to_owned(),
            },
        );
    }
    assert!(
        check(&edited(&[(
            "clamps = { temperature = { min = 0.0, max = 1.99 } }",
            "clamps = { top_p = { max = 0.9 } }",
        )]))
        .is_ok(),
        "a sampling parameter may still be fitted to the vendor's range"
    );
}

#[test]
fn apply_never_drops_lowers_or_raises_the_cap() {
    let spec = valid(BASE);
    let narrowed = DeploymentParams {
        params_remove: BTreeSet::from(["max_tokens".to_owned()]),
        ..DeploymentParams::default()
    };
    let mut req = chat_request(r#"{"model":"m","messages":[],"max_tokens":50}"#);
    assert_eq!(
        apply_chat(
            &spec,
            &mut req,
            &narrowed,
            &full_matrix(&spec, &DeploymentParams::default()),
            UnsupportedPolicy::Drop
        ),
        Err(UnsupportedParam {
            name: "max_tokens".to_owned()
        }),
        "the cap is refused, never dropped"
    );
    assert_eq!(req.max_tokens, Some(50));

    let d = DeploymentParams::default();
    let mut narrow_matrix = full_matrix(&spec, &d);
    narrow_matrix.supported.remove("max_completion_tokens");
    let mut req = chat_request(r#"{"model":"m","messages":[],"max_completion_tokens":50}"#);
    assert_eq!(
        apply_chat(&spec, &mut req, &d, &narrow_matrix, UnsupportedPolicy::Drop),
        Err(UnsupportedParam {
            name: "max_completion_tokens".to_owned()
        })
    );

    let mut over = chat_request(r#"{"model":"m","messages":[],"max_tokens":500}"#);
    apply_chat(
        &spec,
        &mut over,
        &d,
        &full_matrix(&spec, &d),
        UnsupportedPolicy::Reject,
    )
    .unwrap();
    assert_eq!(over.max_tokens, Some(500), "the cap is never lowered");
    let mut under = chat_request(r#"{"model":"m","messages":[],"max_tokens":20}"#);
    apply_chat(
        &spec,
        &mut under,
        &d,
        &full_matrix(&spec, &d),
        UnsupportedPolicy::Reject,
    )
    .unwrap();
    assert_eq!(under.max_tokens, Some(20), "the cap is never raised");
}

const XAI_LIKE: &str = r#"
schema_version = 1
id = "grok_like"
family = "compat_config"
trust = "unverified"

[endpoint]
base_url = "https://api.grok.test/v1"

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[protocols.responses]
stream = true

[params.chat]
output_cap = "max_completion_tokens"
supported = ["max_completion_tokens", "temperature", "stream", "stream_options"]

[params.responses]
output_cap = "max_output_tokens"
supported = ["max_output_tokens", "temperature", "stream"]

[usage]
source = "upstream"
mapping = "openai_chat"

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
"#;

#[test]
fn output_cap_is_named_per_protocol() {
    let spec = valid(XAI_LIKE);
    assert_eq!(
        spec.output_cap_param(SpecProtocol::Chat),
        Some("max_completion_tokens")
    );
    assert_eq!(
        spec.output_cap_param(SpecProtocol::Responses),
        Some("max_output_tokens")
    );
    assert_eq!(
        spec.output_cap_param(SpecProtocol::Messages),
        Some("max_tokens")
    );
    assert_eq!(spec.output_cap_param(SpecProtocol::Embeddings), None);

    let responses: litellm_protocol::responses::Request =
        serde_json::from_str(r#"{"model":"m","input":"hi","max_output_tokens":70}"#).unwrap();
    let bound = bound_of(
        XAI_LIKE,
        Frozen {
            body: Some(FrozenBody::Responses(responses)),
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(output_of(&bound), Decimal::from(70));
    let mut chat = chat_request(r#"{"model":"m","messages":[]}"#);
    chat.max_completion_tokens = Some(40);
    chat.max_tokens = Some(9000);
    let bound = bound_of(
        XAI_LIKE,
        Frozen {
            body: Some(FrozenBody::Chat(chat)),
            ..Frozen::default()
        },
    )
    .unwrap();
    assert_eq!(
        output_of(&bound),
        Decimal::from(40),
        "only the declared cap field counts"
    );
}

fn chat_body(body: &str) -> Option<FrozenBody> {
    Some(FrozenBody::Chat(chat_request(body)))
}

fn messages_body(body: &str) -> Option<FrozenBody> {
    Some(FrozenBody::Messages(serde_json::from_str(body).unwrap()))
}

fn bound_body(text: &str, body: Option<FrozenBody>) -> Result<UpperBound, Unboundable> {
    bound_of(
        text,
        Frozen {
            body,
            ..Frozen::default()
        },
    )
}

const REASONING: Unboundable = Unboundable {
    unit: "output_reasoning",
    reason: "reasoning_not_in_cap",
};
const SERVER_TOOL: Unboundable = Unboundable {
    unit: "server_tool_calls",
    reason: "unbounded",
};
const FILE: Unboundable = Unboundable {
    unit: "file_in",
    reason: "unbounded",
};

#[test]
fn reasoning_outside_the_cap_is_unboundable() {
    let effort = |e: &str| {
        chat_body(&format!(
            r#"{{"model":"m","messages":[],"reasoning_effort":"{e}"}}"#
        ))
    };
    assert_eq!(bound_body(BASE, effort("high")), Err(REASONING));
    assert!(bound_body(BASE, effort("none")).is_ok());
    let thinking = messages_body(
        r#"{"model":"m","max_tokens":100,"messages":[],"thinking":{"type":"enabled","budget_tokens":50}}"#,
    );
    assert_eq!(bound_body(BASE, thinking), Err(REASONING));
    let reasoner = bound_of(
        BASE,
        Frozen {
            model: REASONER,
            ..Frozen::default()
        },
    );
    assert_eq!(
        reasoner,
        Err(REASONING),
        "a reasoning model per the catalog"
    );

    let counted = edited(&[(
        "tool_schema_overhead = \"context_window\"",
        "tool_schema_overhead = \"context_window\"\nreasoning_in_cap = true",
    )]);
    assert!(bound_body(&counted, effort("high")).is_ok());
}

#[test]
fn server_tools_are_unboundable_unless_the_spec_has_none() {
    let web = chat_body(r#"{"model":"m","messages":[],"tools":[{"type":"web_search"}]}"#);
    assert_eq!(bound_body(BASE, web.clone()), Err(SERVER_TOOL));
    let options = chat_body(r#"{"model":"m","messages":[],"web_search_options":{}}"#);
    assert_eq!(bound_body(BASE, options), Err(SERVER_TOOL));
    let function = chat_body(
        r#"{"model":"m","messages":[],"tools":[{"type":"function","function":{"name":"f"}}]}"#,
    );
    assert!(bound_body(BASE, function).is_ok());
    let anthropic = messages_body(
        r#"{"model":"m","max_tokens":100,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search"}]}"#,
    );
    assert_eq!(bound_body(BASE, anthropic), Err(SERVER_TOOL));

    let none = edited(&[(
        "tool_schema_overhead = \"context_window\"",
        "tool_schema_overhead = \"context_window\"\nserver_tools = \"none\"",
    )]);
    assert!(bound_body(&none, web).is_ok());
}

#[test]
fn file_input_is_unboundable_or_bounded_by_the_context() {
    let file = chat_body(
        r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"file","file":{"file_id":"f"}}]}]}"#,
    );
    assert_eq!(bound_body(BASE, file.clone()), Err(FILE));
    let nested = messages_body(
        r#"{"model":"m","max_tokens":100,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"x"}}]}]}]}"#,
    );
    assert_eq!(bound_body(BASE, nested), Err(FILE));
    let responses: litellm_protocol::responses::Request = serde_json::from_str(
        r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_file","file_id":"f"}]}]}"#,
    )
    .unwrap();
    assert_eq!(
        bound_body(BASE, Some(FrozenBody::Responses(responses))),
        Err(FILE)
    );
    let text = chat_body(r#"{"model":"m","messages":[{"role":"user","content":"a file"}]}"#);
    assert!(bound_body(BASE, text).is_ok());

    let context = edited(&[
        (
            "input = \"context_window\"",
            "input = \"tokenizer:o200k_base\"",
        ),
        (
            "tool_schema_overhead = \"context_window\"",
            "tool_schema_overhead = \"context_window\"\nfile_input = \"context_window\"",
        ),
    ]);
    let bound = bound_of(
        &context,
        Frozen {
            body: file,
            input_tokens: Some(10),
            ..Frozen::default()
        },
    )
    .unwrap();
    let max_in = catalog_entry().capabilities.max_input_tokens.unwrap();
    assert_eq!(input_of(&bound), Quantity::from_u64(max_in));
}

const STORED: Unboundable = Unboundable {
    unit: "input_uncached",
    reason: "server_stored_content",
};

fn responses_body(body: &str) -> Option<FrozenBody> {
    Some(FrozenBody::Responses(serde_json::from_str(body).unwrap()))
}

#[test]
fn server_stored_responses_input_is_unboundable_unless_bounded() {
    let stored = [
        r#"{"model":"m","input":"hi","prompt":{"id":"pmpt_1"}}"#,
        r#"{"model":"m","input":"hi","previous_response_id":"resp_1"}"#,
        r#"{"model":"m","input":"hi","conversation":"conv_1"}"#,
    ];
    for body in stored {
        assert_eq!(
            bound_body(BASE, responses_body(body)),
            Err(STORED),
            "{body}"
        );
    }
    let only_tools_bounded = edited(&[(
        "tool_schema_overhead = \"context_window\"",
        "tool_schema_overhead = \"context_window\"\nserver_tools = \"none\"",
    )]);
    assert_eq!(
        bound_body(&only_tools_bounded, responses_body(stored[1])),
        Err(STORED),
        "files of the stored input are still unbounded"
    );
    let bounded = edited(&[(
        "tool_schema_overhead = \"context_window\"",
        "tool_schema_overhead = \"context_window\"\nserver_tools = \"none\"\nfile_input = \"context_window\"",
    )]);
    let max_in = catalog_entry().capabilities.max_input_tokens.unwrap();
    for body in stored {
        let bound = bound_body(&bounded, responses_body(body)).unwrap();
        assert_eq!(input_of(&bound), Quantity::from_u64(max_in), "{body}");
    }
    assert!(bound_body(BASE, responses_body(r#"{"model":"m","input":"hi"}"#)).is_ok());
}

#[test]
fn renaming_the_cap_away_is_rejected() {
    let chat = SpecProtocol::Chat;
    rejects(
        &edited(&[(
            "renames = { max_completion_tokens = \"max_tokens\" }",
            "renames = { max_tokens = \"max_output\" }",
        )]),
        SpecError::CapRemoved {
            protocol: chat,
            name: "max_tokens".to_owned(),
        },
    );
    rejects(
        &edited(&[(
            "renames = { max_completion_tokens = \"max_tokens\" }",
            "renames = { max_completion_tokens = \"max_output\" }",
        )]),
        SpecError::CapRemoved {
            protocol: chat,
            name: "max_completion_tokens".to_owned(),
        },
    );
    rejects(
        &appended(
            "[protocols.messages]\nstream = true\n\n[params.messages]\nsupported = [\"temperature\"]\nrenames = { max_tokens = \"max_output\" }",
        ),
        SpecError::CapRemoved {
            protocol: SpecProtocol::Messages,
            name: "max_tokens".to_owned(),
        },
    );
}

#[test]
fn responses_reasoning_and_server_tools_are_unboundable() {
    let effort = |e: &str| {
        responses_body(&format!(
            r#"{{"model":"m","input":"hi","reasoning":{{"effort":"{e}"}}}}"#
        ))
    };
    assert_eq!(bound_body(BASE, effort("high")), Err(REASONING));
    assert!(bound_body(BASE, effort("none")).is_ok());
    let web = responses_body(r#"{"model":"m","input":"hi","tools":[{"type":"web_search"}]}"#);
    assert_eq!(bound_body(BASE, web), Err(SERVER_TOOL));
    let function =
        responses_body(r#"{"model":"m","input":"hi","tools":[{"type":"function","name":"f"}]}"#);
    assert!(bound_body(BASE, function).is_ok());
    let mcp = messages_body(
        r#"{"model":"m","max_tokens":100,"messages":[],"mcp_servers":[{"type":"url","url":"https://mcp.example.test","name":"x"}]}"#,
    );
    assert_eq!(bound_body(BASE, mcp), Err(SERVER_TOOL));
}

#[test]
fn function_call_output_files_and_unreadable_content_fail_closed() {
    let output_file = responses_body(
        r#"{"model":"m","input":[{"type":"function_call_output","call_id":"c","output":[{"type":"input_file","file_id":"f"}]}]}"#,
    );
    assert_eq!(bound_body(BASE, output_file), Err(FILE));
    let output_text = responses_body(
        r#"{"model":"m","input":[{"type":"function_call_output","call_id":"c","output":"done"}]}"#,
    );
    assert!(bound_body(BASE, output_text).is_ok());
    let unreadable =
        chat_body(r#"{"model":"m","messages":[{"role":"user","content":[{"type":5}]}]}"#);
    assert_eq!(
        bound_body(BASE, unreadable),
        Err(Unboundable {
            unit: "file_in",
            reason: "unreadable_content",
        })
    );
}

const WITH_CONTENT: (&str, &str) = (
    "renames = { max_completion_tokens = \"max_tokens\" }",
    "renames = { max_completion_tokens = \"max_tokens\" }\ncontent = \"flatten_text\"",
);

#[test]
fn only_the_two_content_modes_parse_and_only_on_chat() {
    assert!(check(&edited(&[WITH_CONTENT])).is_ok());
    assert!(
        check(&edited(&[(
            WITH_CONTENT.0,
            "renames = { max_completion_tokens = \"max_tokens\" }\ncontent = \"preserve_cache_control\""
        )]))
        .is_ok()
    );
    for refused in ["list_to_string", "strip", ""] {
        let text = edited(&[(
            WITH_CONTENT.0,
            &format!(
                "renames = {{ max_completion_tokens = \"max_tokens\" }}\ncontent = \"{refused}\""
            ),
        )]);
        assert!(matches!(
            check(&text).unwrap_err().as_slice(),
            [SpecError::Parse(_)]
        ));
    }
    rejects(
        &appended("[protocols.responses]\n[params.responses]\ncontent = \"flatten_text\""),
        SpecError::ContentUnsupported(SpecProtocol::Responses),
    );
}

fn with_extra(declaration: &str) -> ValidatedSpec {
    valid(&appended(declaration))
}

fn apply_extra(
    spec: &ValidatedSpec,
    body: &str,
    policy: UnsupportedPolicy,
) -> Result<ParamReport, UnsupportedParam> {
    let d = DeploymentParams::default();
    apply_chat(
        spec,
        &mut chat_request(body),
        &d,
        &full_matrix(spec, &d),
        policy,
    )
}

#[test]
fn a_declared_extra_parameter_is_forwarded_as_sent() {
    let spec = with_extra("[params.chat.extra.diffusing]\ntype = \"boolean\"");
    let d = DeploymentParams::default();
    let mut req = chat_request(r#"{"model":"m","messages":[],"diffusing":true}"#);
    let report = apply_chat(
        &spec,
        &mut req,
        &d,
        &full_matrix(&spec, &d),
        UnsupportedPolicy::Reject,
    )
    .unwrap();
    assert!(report.dropped.is_empty());
    let body: serde_json::Value =
        serde_json::from_slice(&to_upstream_json(&req, &report).unwrap()).unwrap();
    assert_eq!(body["diffusing"], true);
}

#[test]
fn an_undeclared_extra_parameter_is_still_refused_or_dropped_by_policy() {
    let spec = with_extra("[params.chat.extra.diffusing]\ntype = \"boolean\"");
    let body = r#"{"model":"m","messages":[],"diffusing":true,"realtime":true}"#;
    assert_eq!(
        apply_extra(&spec, body, UnsupportedPolicy::Reject),
        Err(UnsupportedParam {
            name: "realtime".to_owned()
        })
    );
    let report = apply_extra(&spec, body, UnsupportedPolicy::Drop).unwrap();
    assert_eq!(report.dropped, vec!["realtime".to_owned()]);
}

#[test]
fn a_declared_extra_parameter_of_the_wrong_type_or_outside_its_range_is_refused() {
    let spec = with_extra(
        "[params.chat.extra.diffusing]\ntype = \"boolean\"\n\n[params.chat.extra.k]\ntype = \"integer\"\nmin = 1\nmax = 10",
    );
    let refused = |body: &str| {
        let outcome = apply_extra(&spec, body, UnsupportedPolicy::Drop);
        assert!(outcome.is_err(), "{body}");
    };
    refused(r#"{"model":"m","messages":[],"diffusing":"yes"}"#);
    refused(r#"{"model":"m","messages":[],"k":0}"#);
    refused(r#"{"model":"m","messages":[],"k":11}"#);
    refused(r#"{"model":"m","messages":[],"k":5.5}"#);
    refused(r#"{"model":"m","messages":[],"k":"5"}"#);
    for k in [1, 5, 10] {
        let body = format!(r#"{{"model":"m","messages":[],"k":{k}}}"#);
        assert!(
            apply_extra(&spec, &body, UnsupportedPolicy::Reject).is_ok(),
            "{k}"
        );
    }
}

#[test]
fn a_deployment_can_remove_a_declared_extra_parameter() {
    let spec = with_extra("[params.chat.extra.diffusing]\ntype = \"boolean\"");
    let narrowed = DeploymentParams {
        params_remove: BTreeSet::from(["diffusing".to_owned()]),
        ..DeploymentParams::default()
    };
    let mut req = chat_request(r#"{"model":"m","messages":[],"diffusing":true}"#);
    let report = apply_chat(
        &spec,
        &mut req,
        &narrowed,
        &full_matrix(&spec, &narrowed),
        UnsupportedPolicy::Drop,
    )
    .unwrap();
    assert_eq!(report.dropped, vec!["diffusing".to_owned()]);
    assert!(req.extra.is_empty());
}

#[test]
fn extra_parameter_declarations_are_validated() {
    let name = |name: &str| SpecError::InvalidExtraParamName {
        protocol: SpecProtocol::Chat,
        name: name.to_owned(),
    };
    let range = |name: &str| SpecError::InvalidExtraParamRange {
        protocol: SpecProtocol::Chat,
        name: name.to_owned(),
    };
    rejects(
        &appended("[params.chat.extra.temperature]\ntype = \"number\""),
        SpecError::ExtraParamShadowsField {
            protocol: SpecProtocol::Chat,
            name: "temperature".to_owned(),
        },
    );
    rejects(
        &appended("[params.chat.extra.model]\ntype = \"string\""),
        SpecError::ExtraParamShadowsField {
            protocol: SpecProtocol::Chat,
            name: "model".to_owned(),
        },
    );
    rejects(
        &appended("[params.chat.extra.Bad-Name]\ntype = \"string\""),
        name("Bad-Name"),
    );
    rejects(
        &appended("[params.chat.extra.\"\"]\ntype = \"string\""),
        name(""),
    );
    rejects(
        &appended("[params.chat.extra.label]\ntype = \"string\"\nmax = 3"),
        range("label"),
    );
    rejects(
        &appended("[params.chat.extra.k]\ntype = \"integer\"\nmin = 5\nmax = 1"),
        range("k"),
    );
    rejects(
        &appended("[params.chat.extra.k]\ntype = \"integer\"\nmin = 0.5"),
        range("k"),
    );
    rejects(
        &edited(&[(
            "supported = [\"temperature\"",
            "supported = [\"diffusing\", \"temperature\"",
        )]),
        SpecError::UnknownParam {
            protocol: SpecProtocol::Chat,
            name: "diffusing".to_owned(),
        },
    );
    assert!(
        check(&appended(
            "[params.chat.extra.w]\ntype = \"number\"\nmin = 0.5\nmax = 2"
        ))
        .is_ok()
    );
}

fn shaped(body: &str, mode: Option<ContentMode>) -> Result<serde_json::Value, ContentRefused> {
    let mut req = chat_request(body);
    apply_content(&mut req, mode)?;
    Ok(serde_json::to_value(&req).unwrap())
}

const TWO_TEXT_PARTS: &str = r#"{"model":"m","messages":[{"role":"user","content":[
    {"type":"text","text":"ab","cache_control":{"type":"ephemeral"}},{"type":"text","text":"cd"}]}]}"#;

#[test]
fn flatten_text_joins_text_parts_and_refuses_other_parts() {
    let out = shaped(TWO_TEXT_PARTS, Some(ContentMode::FlattenText)).unwrap();
    assert_eq!(out["messages"][0]["content"], "abcd");
    let plain = r#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null}]}"#;
    let out = shaped(plain, Some(ContentMode::FlattenText)).unwrap();
    assert_eq!(out["messages"][0]["content"], "hi");
    assert!(out["messages"][1]["content"].is_null());
    let image = r#"{"model":"m","messages":[{"role":"user","content":[
        {"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"https://x.test/a.png"}}]}]}"#;
    assert_eq!(
        shaped(image, Some(ContentMode::FlattenText)),
        Err(ContentRefused)
    );
    let untyped = r#"{"model":"m","messages":[{"role":"user","content":[{"text":"a"}]}]}"#;
    assert_eq!(
        shaped(untyped, Some(ContentMode::FlattenText)),
        Err(ContentRefused)
    );
}

const MARKED: &str = r#"{"model":"m","messages":[
    {"role":"system","content":"s","cache_control":{"type":"ephemeral"}},
    {"role":"user","content":[{"type":"text","text":"ab","cache_control":{"type":"ephemeral"}}]}]}"#;

#[test]
fn cache_control_is_removed_unless_the_mode_preserves_it() {
    for mode in [None, Some(ContentMode::FlattenText)] {
        let out = shaped(MARKED, mode).unwrap();
        assert!(
            out["messages"][0].get("cache_control").is_none(),
            "{mode:?}"
        );
        let part = &out["messages"][1]["content"];
        assert!(
            part.is_string() || part[0].get("cache_control").is_none(),
            "{mode:?}"
        );
    }
    let kept = shaped(MARKED, Some(ContentMode::PreserveCacheControl)).unwrap();
    assert_eq!(kept["messages"][0]["cache_control"]["type"], "ephemeral");
    assert_eq!(
        kept["messages"][1]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );
    let stripped = shaped(MARKED, None).unwrap();
    assert_eq!(stripped["messages"][1]["content"][0]["text"], "ab");
}

#[test]
fn protocol_auth_is_checked_like_the_spec_auth() {
    rejects(
        &appended("[auth.messages]\nheader = \"x-api-key\""),
        SpecError::AuthWithoutProtocol(SpecProtocol::Messages),
    );
    rejects(
        &appended("[auth.chat]\nheader = \"x-api-key\"\nstatic_headers = { cookie = \"a\" }"),
        SpecError::ForbiddenStaticHeader("cookie".to_owned()),
    );
    rejects(
        &appended("[auth.chat]\nheader = \"x-{region}-key\""),
        SpecError::Placeholder("auth.chat.header".to_owned()),
    );
    assert!(check(&appended("[auth.chat]\nheader = \"x-api-key\"\nstatic_headers = { \"anthropic-version\" = \"2023-06-01\" }")).is_ok());
}

#[test]
fn the_default_unreadable_usage_setting_is_left_out_of_the_canonical_spec() {
    let base = valid(BASE);
    assert!(!base.spec().canonical_toml().unwrap().contains("unreadable"));
    let estimated = valid(&edited(&[(
        "mapping = \"openai_chat\"",
        "mapping = \"openai_chat\"\nunreadable = \"estimated\"",
    )]));
    let canonical = estimated.spec().canonical_toml().unwrap();
    assert!(canonical.contains("unreadable = \"estimated\""));
    assert_ne!(base.hash(), estimated.hash());
}

fn required_text() -> String {
    edited(&[
        ("base_url = \"https://api.acme.test/v1\"\n", ""),
        (
            "base_url_override = \"deployment\"",
            "base_url_override = \"required\"",
        ),
    ])
}

#[test]
fn a_spec_that_requires_the_deployment_base_url_declares_none_and_the_others_must() {
    let required = valid(&required_text());
    assert!(required.spec().endpoint.base_url.is_none());
    assert!(
        !required
            .spec()
            .canonical_toml()
            .unwrap()
            .contains("base_url =")
    );
    rejects(
        &edited(&[(
            "base_url_override = \"deployment\"",
            "base_url_override = \"required\"",
        )]),
        SpecError::RequiredBaseUrlPinned,
    );
    rejects(
        &edited(&[("base_url = \"https://api.acme.test/v1\"\n", "")]),
        SpecError::MissingBaseUrl,
    );
    let never = edited(&[
        ("base_url = \"https://api.acme.test/v1\"\n", ""),
        ("base_url_override = \"deployment\"\n", ""),
    ]);
    rejects(&never, SpecError::MissingBaseUrl);
    assert!(
        valid(BASE)
            .spec()
            .canonical_toml()
            .unwrap()
            .contains("base_url =")
    );
}

#[test]
fn a_deployment_of_a_required_spec_must_supply_its_base_url() {
    let supplied = Url::parse("https://llm.example.test/v1").unwrap();
    let required = valid(&required_text());
    assert_eq!(required.deployment_base_url(None), Err(BaseUrlMissing));
    assert_eq!(
        required.deployment_base_url(Some(&supplied)),
        Ok(supplied.clone())
    );
    assert_eq!(required.base_url(&supplied), Ok(&supplied));
    let pinned = valid(BASE);
    assert_eq!(
        pinned.deployment_base_url(None).unwrap().as_str(),
        "https://api.acme.test/v1"
    );
    assert_eq!(pinned.deployment_base_url(Some(&supplied)), Ok(supplied));
}

#[test]
fn allowed_values_name_a_supported_parameter_and_list_values_it_can_take() {
    let restricted = |body: &str| appended(&format!("[params.chat.allowed_values]\n{body}"));
    assert!(check(&restricted("n = [1]")).is_ok());
    assert!(check(&restricted("\"stream_options.include_usage\" = [true]")).is_ok());
    let chat = SpecProtocol::Chat;
    rejects(
        &restricted("logprobs = [true]"),
        SpecError::AllowedValuesNotSupported {
            protocol: chat,
            name: "logprobs".to_owned(),
        },
    );
    rejects(
        &restricted("n = []"),
        SpecError::AllowedValuesEmpty {
            protocol: chat,
            name: "n".to_owned(),
        },
    );
    rejects(
        &restricted("n = [\"one\"]"),
        SpecError::InvalidAllowedValue {
            protocol: chat,
            name: "n".to_owned(),
        },
    );
    rejects(
        &restricted("\"stream_options.include.usage\" = [true]"),
        SpecError::InvalidAllowedValuesKey {
            protocol: chat,
            name: "stream_options.include.usage".to_owned(),
        },
    );
    rejects(
        &restricted("\"stream_options.\" = [true]"),
        SpecError::InvalidAllowedValuesKey {
            protocol: chat,
            name: "stream_options.".to_owned(),
        },
    );
}

// ---- A breached attestation revokes the enforced output cap ([用户裁定 2026-12-06：ruling 88]) ----

const OUTPUT_CAP_NOT_ENFORCED: Unboundable = Unboundable {
    unit: "output_text",
    reason: "output_cap_not_enforced",
};

/// A trust source a test switches, recording which spec each bound asked about.
#[derive(Default)]
struct SwitchedTrust {
    revoked: std::sync::atomic::AtomicBool,
    asked: std::sync::Mutex<Vec<(String, [u8; 32])>>,
}

impl CapTrust for SwitchedTrust {
    fn cap_trusted(&self, spec_id: &str, hash: &[u8; 32]) -> bool {
        self.asked.lock().unwrap().push((spec_id.to_owned(), *hash));
        !self.revoked.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[test]
fn a_revoked_cap_makes_every_new_bound_of_the_spec_unboundable_under_the_hard_budget_rule() {
    let spec = Arc::new(valid(BASE));
    let hash = spec.hash();
    let trust = Arc::new(SwitchedTrust::default());
    let bound =
        cost_bound(Arc::clone(&spec)).with_cap_trust(Arc::clone(&trust) as Arc<dyn CapTrust>);

    assert!(
        bound_by(&bound, Frozen::default()).is_ok(),
        "the cap is trusted before a breach"
    );
    assert_eq!(*trust.asked.lock().unwrap(), [("acme_ai".to_owned(), hash)]);

    trust
        .revoked
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let refused = bound_by(&bound, Frozen::default()).unwrap_err();
    assert_eq!(refused, OUTPUT_CAP_NOT_ENFORCED);
    // Not a price reason: a hard budget refuses it at admission, a call with no hard budget
    // follows the existing rule for an unboundable call.
    assert!(!refused.refused_under_every_scope());
    let client_cap = Frozen {
        max_tokens: Some(16),
        ..Frozen::default()
    };
    assert_eq!(bound_by(&bound, client_cap), Err(OUTPUT_CAP_NOT_ENFORCED));
}

#[test]
fn a_spec_without_a_trust_source_keeps_its_declared_cap() {
    assert!(bound_by(&cost_bound(Arc::new(valid(BASE))), Frozen::default()).is_ok());
}

fn served_attested(case: &str) -> (Arc<AppendedSpecs>, [u8; 32]) {
    let d = litellm_test_suite::dist_dir(case).unwrap();
    std::fs::write(
        d.join("acme.toml"),
        edited(&[(r#"trust = "unverified""#, r#"trust = "attested""#)]),
    )
    .unwrap();
    let builtin =
        SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap();
    let specs = AppendedSpecs::load(std::slice::from_ref(&d), &builtin, builtin_names());
    let hash = specs.loaded().get("acme_ai").unwrap().hash();
    specs.refresh(&BTreeSet::from([("acme_ai".to_owned(), hash)]));
    specs.built(&Arc::new(ProviderRegistry::default()));
    (specs, hash)
}

#[test]
fn a_breach_read_by_the_served_specs_revokes_the_running_cap_and_is_reported_once() {
    let (specs, hash) = served_attested("spec_bound_breach_revokes_cap");
    let running = Arc::clone(specs.loaded().get("acme_ai").unwrap());
    let bound = cost_bound(running).with_cap_trust(Arc::clone(&specs) as Arc<dyn CapTrust>);
    let attested = BTreeSet::from([("acme_ai".to_owned(), hash)]);

    let report = specs.refresh(&attested);
    assert!(report.breached.is_empty());
    assert!(
        bound_by(&bound, Frozen::default()).is_ok(),
        "an attested cap is trusted"
    );

    // The breach flag takes the attestation out of the attested set the next read returns.
    let report = specs.refresh(&BTreeSet::new());
    assert_eq!(
        report.breached,
        [("acme_ai".to_owned(), hash)],
        "the breach is reported"
    );
    assert_eq!(
        bound_by(&bound, Frozen::default()),
        Err(OUTPUT_CAP_NOT_ENFORCED)
    );
    assert_eq!(
        specs.attested("acme_ai"),
        Some(("acme_ai".to_owned(), hash)),
        "the breach review keeps naming the running spec"
    );

    let report = specs.refresh(&BTreeSet::new());
    assert!(report.breached.is_empty(), "one breach is reported once");
    assert_eq!(
        bound_by(&bound, Frozen::default()),
        Err(OUTPUT_CAP_NOT_ENFORCED)
    );

    // Attesting the same hash again is the review: the cap is trusted again, and a later breach
    // is a new one.
    assert!(specs.refresh(&attested).breached.is_empty());
    assert!(bound_by(&bound, Frozen::default()).is_ok());
    assert_eq!(
        specs.refresh(&BTreeSet::new()).breached,
        [("acme_ai".to_owned(), hash)]
    );
}

#[test]
fn a_running_unverified_spec_is_never_reported_breached() {
    let d = litellm_test_suite::dist_dir("spec_bound_unverified_not_breached").unwrap();
    std::fs::write(d.join("acme.toml"), BASE).unwrap();
    let builtin =
        SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap();
    let specs = AppendedSpecs::load(std::slice::from_ref(&d), &builtin, builtin_names());
    specs.built(&Arc::new(ProviderRegistry::default()));
    assert!(specs.refresh(&BTreeSet::new()).breached.is_empty());
}

/// An ops alert writer that keeps what it was asked to write.
#[derive(Default)]
struct RecordedOps(std::sync::Mutex<Vec<OpsAlert>>);

impl OpsAlertWriter for RecordedOps {
    fn emit<'a>(
        &'a self,
        a: &'a OpsAlert,
    ) -> futures_util::future::BoxFuture<'a, Result<(), AlertWriteError>> {
        self.0.lock().unwrap().push(a.clone());
        Box::pin(std::future::ready(Ok(())))
    }
}

#[tokio::test]
async fn a_breach_delivers_one_ops_alert_naming_the_spec_and_its_hash() {
    let (specs, hash) = served_attested("spec_bound_breach_alert");
    let ops = RecordedOps::default();
    for _ in 0..3 {
        let report = specs.refresh(&BTreeSet::new());
        alert_breached_attestations(&ops, &report.breached).await;
    }
    let sent = ops.0.lock().unwrap().clone();
    assert_eq!(sent.len(), 1, "three reads of one breach deliver one alert");
    let alert = &sent[0];
    assert_eq!(alert.alert_type, AlertType::AppendedSpecAttestationBreached);
    assert_eq!(
        alert.level,
        AlertType::AppendedSpecAttestationBreached.default_level()
    );
    assert!(alert.alert_type.is_ops());
    assert_eq!(alert.org, None);
    let hex = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert!(
        alert.summary.contains("acme_ai") && alert.summary.contains(&hex),
        "{}",
        alert.summary
    );
    assert_eq!(
        alert.detail,
        serde_json::json!({ "spec_id": "acme_ai", "spec_hash": hex })
    );
}
