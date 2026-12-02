//! Production naming of tokenizers (plan P5 Task 6): the names a built-in spec may use are the
//! ones `infra-tokenizer` serves, and `[tokenizers]` reaches the loader.

use std::sync::Arc;

use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec, SpecError};
use litellm_infra_providers_compat::validate::{SpecSet, validate};
use litellm_infra_tokenizer::builtin_names;
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{DeploymentView, PriceLookup, Provider, ProviderId};
use serial_test::serial;
use ulid::Ulid;
use url::Url;

use super::config::check_config;
use super::{Fixture, set};

const SPEC_ID: &str = "groq";

fn spec_text(input: &str) -> String {
    let (_, text) = BUILTIN_SPECS.iter().find(|(id, _)| *id == SPEC_ID).unwrap();
    let from = "input = \"context_window\"";
    assert!(text.contains(from));
    text.replacen(from, &format!("input = \"{input}\""), 1)
}

fn check(text: &str, tokenizers: &[&'static str]) -> Result<(), Vec<SpecError>> {
    let spec = ProviderSpec::from_toml(text).unwrap();
    validate(spec, &KnownIds::default(), tokenizers, builtin_registry()).map(|_| ())
}

#[test]
fn production_spec_naming_a_pinned_tokenizer_validates() {
    let text = spec_text("tokenizer:gpt2");
    check(&text, &builtin_names()).unwrap();
    let errors = check(&text, &[]).unwrap_err();
    assert!(errors.contains(&SpecError::UnknownTokenizer("gpt2".to_owned())));
}

#[test]
fn builtin_specs_validate_against_the_production_name_list() {
    SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap();
}

struct NoPrices;

impl PriceLookup for NoPrices {
    fn model(&self, _: &PriceVersion, _: &ProviderId, _: &str) -> Option<Arc<CatalogEntry>> {
        None
    }
}

struct Now;

impl Clock for Now {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-10T00:00:00Z".parse().unwrap()
    }
}

#[test]
fn capabilities_tokenizer_is_some_for_a_spec_that_names_one() {
    let spec = ProviderSpec::from_toml(&spec_text("tokenizer:gpt2")).unwrap();
    let valid = validate(
        spec,
        &KnownIds::default(),
        &builtin_names(),
        builtin_registry(),
    )
    .unwrap();
    let adapter = CompatAdapter::new(
        CompatDeps {
            http: HttpClients::new(HttpConfig::default()).unwrap(),
            global_policy: UrlPolicy::with_allowed(Vec::new()),
            quirks: builtin_registry(),
            prices: Arc::new(NoPrices),
            clock: Arc::new(Now),
            estimate_margin_permille: 100,
            ids: Arc::new(litellm_app::UlidGen),
        },
        Arc::new(valid),
    )
    .unwrap();
    let base = Url::parse("https://api.groq.com/openai/v1").unwrap();
    let row = DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: SPEC_ID.to_owned(),
        endpoint: Endpoint::Url {
            base_url: base.clone(),
        },
        upstream_model: "some-model".to_owned(),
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
    };
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    assert_eq!(adapter.capabilities(&view).tokenizer, Some("gpt2"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn tokenizers_section_takes_a_dir_and_rejects_unknown_keys() {
    let fx = Fixture::new("server_tokenizers_section");
    let mut valid = fx.config();
    set(
        &mut valid,
        "tokenizers.dir",
        toml::Value::String("/var/lib/litellm/tokenizers".to_owned()),
    );
    let (code, stderr) = check_config("server_tokenizers_dir", &toml::to_string(&valid).unwrap());
    assert_eq!(code, Some(0), "{stderr}");

    let mut unknown = fx.config();
    set(
        &mut unknown,
        "tokenizers.directory",
        toml::Value::String("x".to_owned()),
    );
    let (code, stderr) = check_config(
        "server_tokenizers_unknown",
        &toml::to_string(&unknown).unwrap(),
    );
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("tokenizers"), "{stderr}");
}
