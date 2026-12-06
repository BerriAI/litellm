//! How a spec declares the call-shape services beyond chat (plan P5 Task 9, design §7.4.2): what
//! validates, which ports a declared service fills, how it is routed and bounded.

use std::sync::Arc;

use bytes::Bytes;
use litellm_domain::cost::bound::Unboundable;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::version::PriceVersion;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::services::{ServiceImpl, ServiceRegistry};
use litellm_infra_providers_compat::spec::{
    KnownIds, ProviderSpec, SpecError, SpecProtocol, SpecService, ValidatedSpec,
};
use litellm_infra_providers_compat::validate::{validate, validate_services};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, FrozenRequest, PriceLookup, Protocol, Provider, ProviderId,
    ProviderPorts, UpstreamError,
};
use litellm_protocol::rerank;
use serde_json::json;

use super::wire::{FixedClock, RealCatalog, Target, http, loopback, price};

pub(crate) const BASE: &str = r#"
schema_version = 1
id = "mistral"
family = "compat_config"
trust = "unverified"

[endpoint]
base_url = "https://api.acme.test/v1"
base_url_override = "deployment"

[endpoint.paths]
rerank = "/rerank"
image_generations = "/images/generations"
audio_speech = "/audio/speech"

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[params.chat]
output_cap = "max_tokens"
supported = ["max_tokens", "stream", "stream_options"]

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

const RERANK: &str = "\n[services.rerank]\nunits = \"search_units\"\n";

fn with(extra: &str) -> String {
    format!("{BASE}{extra}")
}

fn check(text: &str) -> Result<ValidatedSpec, Vec<SpecError>> {
    let spec = ProviderSpec::from_toml(text).unwrap();
    validate(
        spec,
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
    )
}

fn errors(text: &str) -> Vec<SpecError> {
    check(text).err().unwrap()
}

pub(crate) fn deps() -> CompatDeps {
    CompatDeps {
        http: http(),
        global_policy: loopback(),
        quirks: builtin_registry(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    }
}

pub(crate) fn adapter(text: &str) -> CompatAdapter {
    CompatAdapter::new(deps(), Arc::new(check(text).unwrap())).unwrap()
}

pub(crate) fn adapter_priced(text: &str, prices: Arc<dyn PriceLookup>) -> CompatAdapter {
    let deps = CompatDeps { prices, ..deps() };
    CompatAdapter::new(deps, Arc::new(check(text).unwrap())).unwrap()
}

pub(super) fn adapter_of(spec: ValidatedSpec) -> CompatAdapter {
    CompatAdapter::new(deps(), Arc::new(spec)).unwrap()
}

fn service_ports(ports: &ProviderPorts) -> [bool; 5] {
    [
        ports.families.images.is_some(),
        ports.families.audio.is_some(),
        ports.families.moderations.is_some(),
        ports.families.rerank.is_some(),
        ports.families.ocr.is_some(),
    ]
}

#[test]
fn spec_with_a_rerank_service_exposes_only_the_rerank_port() {
    let ports = adapter(&with(RERANK)).ports();
    assert_eq!(service_ports(&ports), [false, false, false, true, false]);
    assert!(ports.chat.is_some(), "the declared chat protocol stays");
}

#[test]
fn each_declared_service_family_fills_its_own_port() {
    let media = with(
        "\n[services.images_generate]\nunits = \"count\"\n\n[services.audio_speech]\nunits = \"characters\"\n",
    );
    assert_eq!(
        service_ports(&adapter(&media).ports()),
        [true, true, false, false, false]
    );
    let paths = |name: &str, service: &str, units: &str| {
        with(&format!("\n[services.{service}]\nunits = \"{units}\"\n")).replace(
            "[endpoint.paths]",
            &format!("[endpoint.paths]\n{name} = \"/{name}\""),
        )
    };
    assert_eq!(
        service_ports(&adapter(&paths("moderations", "moderations", "tokens")).ports()),
        [false, false, true, false, false]
    );
    assert_eq!(
        service_ports(&adapter(&paths("ocr", "ocr", "pages")).ports()),
        [false, false, false, false, true]
    );
}

#[test]
fn a_spec_without_services_exposes_no_service_port() {
    let ports = adapter(BASE).ports();
    assert_eq!(service_ports(&ports), [false; 5]);
}

#[test]
fn service_without_a_resolvable_path_is_rejected() {
    let moderations = with("\n[services.moderations]\nunits = \"tokens\"\n");
    assert_eq!(
        errors(&moderations),
        [SpecError::ServiceWithoutPath(SpecService::Moderations)]
    );
    let native = with("\n[services.moderations]\nunits = \"tokens\"\nnative = \"x\"\n")
        .replace("trust = \"unverified\"", "trust = \"builtin\"");
    assert!(check(&native).is_ok());
}

#[test]
fn service_units_must_name_a_registered_service_unit() {
    let seconds = with("\n[services.rerank]\nunits = \"seconds\"\n");
    assert_eq!(
        errors(&seconds),
        [SpecError::ServiceUnitsNotMetered {
            service: SpecService::Rerank,
            units: litellm_infra_providers_compat::spec::ServiceUnits::Seconds,
        }]
    );
    let unknown = with("\n[services.rerank]\nunits = \"furlongs\"\n");
    assert!(matches!(
        ProviderSpec::from_toml(&unknown),
        Err(SpecError::Parse(_))
    ));
    for ok in [
        "[services.rerank]\nunits = \"search_units\"",
        "[services.rerank]\nunits = \"queries\"",
        "[services.images_generate]\nunits = \"pixels\"",
        "[services.images_generate]\nunits = \"count\"",
        "[services.audio_speech]\nunits = \"characters\"",
    ] {
        assert!(check(&with(&format!("\n{ok}\n"))).is_ok(), "{ok}");
    }
    let pages = with("\n[services.images_generate]\nunits = \"pages\"\n");
    assert_eq!(errors(&pages).len(), 1);
}

#[test]
fn a_service_streams_only_where_its_upstream_can() {
    let rerank = with("\n[services.rerank]\nunits = \"search_units\"\nstream = true\n");
    assert_eq!(
        errors(&rerank),
        [SpecError::ServiceNotStreamable(SpecService::Rerank)]
    );
    let speech = with("\n[services.audio_speech]\nunits = \"characters\"\nstream = true\n");
    assert!(check(&speech).is_ok());
}

struct RerankImpl;

impl ServiceImpl for RerankImpl {
    fn service(&self) -> SpecService {
        SpecService::Rerank
    }

    fn request(&self, request: serde_json::Value) -> Result<serde_json::Value, UpstreamError> {
        Ok(request)
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        Ok(wire)
    }
}

static REGISTERED: RerankImpl = RerankImpl;

static REGISTRY: ServiceRegistry = phf::phf_map! {
    "acme_rerank" => &REGISTERED,
};

fn native(service: &str, id: &str) -> ProviderSpec {
    let text = with(&format!(
        "\n[services.{service}]\nunits = \"{}\"\nnative = \"{id}\"\n",
        if service == "rerank" {
            "search_units"
        } else {
            "pages"
        }
    ))
    .replace("trust = \"unverified\"", "trust = \"builtin\"")
    .replace("[endpoint.paths]", "[endpoint.paths]\nocr = \"/ocr\"");
    ProviderSpec::from_toml(&text).unwrap()
}

#[test]
fn native_service_impl_id_must_be_registered() {
    assert_eq!(
        validate_services(&native("rerank", "acme_rerank"), &REGISTRY),
        []
    );
    assert_eq!(
        validate_services(&native("rerank", "nobody"), &REGISTRY),
        [SpecError::ServiceNativeUnregistered {
            service: SpecService::Rerank,
            native: "nobody".to_owned(),
        }]
    );
    assert_eq!(
        validate_services(&native("ocr", "acme_rerank"), &REGISTRY),
        [SpecError::ServiceNativeMismatch {
            service: SpecService::Ocr,
            native: "acme_rerank".to_owned(),
        }]
    );
}

#[test]
fn a_native_implementation_is_for_built_in_specs_only() {
    let text = with("\n[services.rerank]\nunits = \"search_units\"\nnative = \"acme_rerank\"\n");
    assert_eq!(
        errors(&text),
        [SpecError::ServiceNativeUntrusted(SpecService::Rerank)]
    );
}

pub(crate) fn frozen(body: FrozenBody) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body,
        raw: Bytes::new(),
        input_tokens: Some(10),
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

#[test]
fn service_without_evidence_is_unboundable_under_hard_budget() {
    let native = with("\n[services.rerank]\nunits = \"search_units\"\nnative = \"acme_rerank\"\n")
        .replace("trust = \"unverified\"", "trust = \"builtin\"");
    let target = Target::new("mistral", "https://api.acme.test/v1", "codestral-latest");
    let view = target.view();
    let rerank: rerank::Request = serde_json::from_value(
        json!({"model": "codestral-latest", "query": "q", "documents": ["a", "b"]}),
    )
    .unwrap();
    let request = frozen(FrozenBody::Media(MediaBody::Rerank(rerank)));
    // Ruling 118: the catalog row prices codestral's tokens only, so the search units the
    // service bills are refused for their price before the missing evidence is.
    let unpriced = adapter(&native).bound(&view, &request, &price());
    assert_eq!(
        unpriced.err(),
        Some(Unboundable {
            unit: "input_queries",
            reason: "price_missing"
        })
    );
    let adapter = adapter_priced(&native, Arc::new(CodestralWithQueries::new()));
    let service = adapter.bound(&view, &request, &price());
    assert_eq!(
        service.err(),
        Some(Unboundable {
            unit: "rerank",
            reason: "no_evidence"
        })
    );
    let chat = serde_json::from_value(json!({
        "model": "codestral-latest",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16
    }))
    .unwrap();
    let bounded = adapter.bound(&view, &frozen(FrozenBody::Chat(chat)), &price());
    assert!(bounded.is_ok(), "{bounded:?}");
}

/// The catalog's codestral row with a per-query rate, so a rerank service's search units are
/// priced and the bound reaches the checks behind the price.
struct CodestralWithQueries(CatalogDocument);

impl CodestralWithQueries {
    fn new() -> CodestralWithQueries {
        let doc = json!({
            "mistral/codestral-latest": {
                "litellm_provider": "mistral",
                "mode": "chat",
                "input_cost_per_token": 3e-07,
                "output_cost_per_token": 9e-07,
                "input_cost_per_query": 0.002,
                "max_input_tokens": 128000,
                "max_output_tokens": 128000
            }
        });
        CodestralWithQueries(parse_document(doc.to_string().as_bytes()).unwrap())
    }
}

impl PriceLookup for CodestralWithQueries {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(&self.0, &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

#[test]
fn unsupported_service_on_a_deployment_is_filtered_by_capability() {
    let adapter = adapter(&with(RERANK));
    let target = Target::new("mistral", "https://api.acme.test/v1", "any-model");
    let native = adapter.capabilities(&target.view()).native;
    assert!(native.contains(Protocol::Rerank));
    assert!(native.contains(Protocol::Chat));
    for absent in [
        Protocol::ImageGeneration,
        Protocol::Speech,
        Protocol::Moderations,
        Protocol::Ocr,
    ] {
        assert!(!native.contains(absent), "{absent:?}");
    }
}

#[test]
fn a_model_rule_narrows_the_protocols_but_not_the_services() {
    let rules = with(RERANK)
        + "\n[[protocols.model_rules]]\nmatch = \"narrow-*\"\nendpoints = [\"chat\"]\n";
    let spec = check(&rules).unwrap();
    assert!(
        spec.endpoints_for("narrow-1").contains(Protocol::Rerank),
        "a rule over the generative protocols must not remove a declared service"
    );
    assert!(spec.endpoints_for("narrow-1").contains(Protocol::Chat));
}

#[test]
fn declared_services_are_part_of_the_spec_hash() {
    let plain = check(BASE).unwrap();
    let served = check(&with(RERANK)).unwrap();
    assert_ne!(plain.hash(), served.hash());
    assert!(
        served
            .spec()
            .canonical_toml()
            .unwrap()
            .contains("[services.rerank]")
    );
    assert_eq!(
        SpecService::ALL
            .into_iter()
            .filter_map(|service| service.protocol())
            .map(SpecService::of)
            .collect::<Vec<_>>(),
        SpecService::ALL
            .into_iter()
            .filter(|service| service.protocol().is_some())
            .map(Some)
            .collect::<Vec<_>>()
    );
    assert!(
        SpecProtocol::ALL
            .iter()
            .all(|p| SpecService::of(p.protocol()).is_none())
    );
}

#[test]
fn a_rerank_chunk_size_is_part_of_the_spec_only_when_declared() {
    let plain = check(&with(RERANK)).unwrap();
    let chunked = check(&with(
        "\n[services.rerank]\nunits = \"search_units\"\nchunk_tokens = 4096\n",
    ))
    .unwrap();
    assert!(
        !plain
            .spec()
            .canonical_toml()
            .unwrap()
            .contains("chunk_tokens")
    );
    assert!(
        chunked
            .spec()
            .canonical_toml()
            .unwrap()
            .contains("chunk_tokens = 4096")
    );
    assert_ne!(plain.hash(), chunked.hash());
}

#[test]
fn a_chunk_size_is_valid_only_for_a_rerank_metered_in_search_units() {
    let zero = with("\n[services.rerank]\nunits = \"search_units\"\nchunk_tokens = 0\n");
    assert_eq!(
        errors(&zero),
        [SpecError::ServiceChunkTokensZero(SpecService::Rerank)]
    );
    for misplaced in [
        "\n[services.rerank]\nunits = \"queries\"\nchunk_tokens = 100\n",
        "\n[services.rerank]\nunits = \"tokens\"\nchunk_tokens = 100\n",
        "\n[services.images_generate]\nunits = \"count\"\nchunk_tokens = 100\n",
    ] {
        assert_eq!(errors(&with(misplaced)).len(), 1, "{misplaced}");
    }
}

const RESOURCE_PATHS: &str = "[endpoint.paths]\nfiles = \"/files\"\nvideos = \"/videos\"";

fn with_resources(extra: &str) -> String {
    format!("{BASE}{extra}").replace("[endpoint.paths]", RESOURCE_PATHS)
}

const VIDEO_OK: &str =
    "\n[services.video_create]\nunits = \"seconds\"\nstatus_map = { done = \"completed\" }\n";

#[test]
fn files_and_video_services_validate_against_their_own_rules() {
    assert!(check(&with_resources("\n[services.files]\nunits = \"count\"\n")).is_ok());
    assert!(check(&with_resources(VIDEO_OK)).is_ok());

    let no_path = with("\n[services.files]\nunits = \"count\"\n");
    assert_eq!(
        errors(&no_path),
        [SpecError::ServiceWithoutPath(SpecService::Files)]
    );
    let wrong_units = with_resources("\n[services.files]\nunits = \"seconds\"\n");
    assert_eq!(errors(&wrong_units).len(), 1);
    let no_status = with_resources("\n[services.video_create]\nunits = \"seconds\"\n");
    assert_eq!(
        errors(&no_status),
        [SpecError::ServiceStatusMapWithoutCompleted]
    );
    let never_completes = with_resources(
        "\n[services.video_create]\nunits = \"seconds\"\nstatus_map = { boom = \"failed\" }\n",
    );
    assert_eq!(
        errors(&never_completes),
        [SpecError::ServiceStatusMapWithoutCompleted]
    );
    let streams = with_resources(
        "\n[services.video_create]\nunits = \"seconds\"\nstatus_map = { done = \"completed\" }\nstream = true\n",
    );
    assert_eq!(
        errors(&streams),
        [SpecError::ServiceNotStreamable(SpecService::VideoCreate)]
    );
}

#[test]
fn a_status_map_belongs_to_video_create_only() {
    let files = with_resources(
        "\n[services.files]\nunits = \"count\"\nstatus_map = { done = \"completed\" }\n",
    );
    assert_eq!(
        errors(&files),
        [SpecError::ServiceStatusMapMisplaced(SpecService::Files)]
    );
    let unknown_end = with_resources(
        "\n[services.video_create]\nunits = \"seconds\"\nstatus_map = { done = \"finished\" }\n",
    );
    assert!(matches!(
        ProviderSpec::from_toml(&unknown_end),
        Err(SpecError::Parse(_))
    ));
}

#[test]
fn a_content_path_is_an_absolute_path_with_one_id_segment() {
    let with_path = |path: &str| with_resources(&format!("{VIDEO_OK}content_path = \"{path}\"\n"));
    for ok in ["/videos/{id}/content", "/{id}", "/a/b/{id}/c"] {
        assert!(check(&with_path(ok)).is_ok(), "{ok}");
    }
    for bad in [
        "videos/{id}/content",
        "/videos/content",
        "/videos/{id}/{id}",
        "/videos/{id}/../x",
        "/videos//{id}",
        "/videos/{id}?x=1",
        "/videos/{id}#f",
        "/vid{id}eos/{id}",
        "/videos/%2e%2e/{id}",
        "/videos/{id}/",
    ] {
        assert_eq!(
            errors(&with_path(bad)),
            [SpecError::ServiceContentPathInvalid(
                SpecService::VideoCreate
            )],
            "{bad}"
        );
    }
    let rerank =
        with("\n[services.rerank]\nunits = \"search_units\"\ncontent_path = \"/x/{id}\"\n");
    assert_eq!(
        errors(&rerank),
        [SpecError::ServiceContentPathMisplaced(SpecService::Rerank)]
    );
}

#[test]
fn the_resource_fields_are_part_of_the_spec_hash_only_when_declared() {
    let plain = check(&with_resources(VIDEO_OK)).unwrap();
    let mapped = check(&with_resources(
        "\n[services.video_create]\nunits = \"seconds\"\nstatus_map = { done = \"completed\", dead = \"failed\" }\ncontent_path = \"/v/{id}\"\n",
    ))
    .unwrap();
    let canonical = plain.spec().canonical_toml().unwrap();
    assert!(canonical.contains("status_map"));
    assert!(!canonical.contains("content_path"));
    assert!(
        mapped
            .spec()
            .canonical_toml()
            .unwrap()
            .contains("content_path")
    );
    assert_ne!(plain.hash(), mapped.hash());
}

#[test]
fn a_batches_service_needs_a_path_and_a_status_that_completes() {
    let paths = |extra: &str| {
        with(extra).replace(
            "[endpoint.paths]",
            "[endpoint.paths]\nbatches = \"/batch/jobs\"",
        )
    };
    let ok = "\n[services.batches]\nunits = \"count\"\nstatus_map = { SUCCESS = \"completed\" }\n";
    assert!(check(&paths(ok)).is_ok());
    assert_eq!(
        errors(&with(ok)),
        [SpecError::ServiceWithoutPath(SpecService::Batches)]
    );
    assert_eq!(
        errors(&paths("\n[services.batches]\nunits = \"count\"\n")),
        [SpecError::ServiceStatusMapWithoutCompleted]
    );
    assert_eq!(
        errors(&paths(
            "\n[services.batches]\nunits = \"count\"\nstatus_map = { FAILED = \"failed\" }\n"
        )),
        [SpecError::ServiceStatusMapWithoutCompleted]
    );
    assert_eq!(
        errors(&paths(&format!("{ok}content_path = \"/x/{{id}}\"\n"))),
        [SpecError::ServiceContentPathMisplaced(SpecService::Batches)]
    );
    assert_eq!(
        errors(&paths(&format!("{ok}stream = true\n"))),
        [SpecError::ServiceNotStreamable(SpecService::Batches)]
    );
}
