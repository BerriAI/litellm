//! How the family crates assemble their adapters (plan P5 Task 8): what each `all` registers, and
//! that a provider added beside them needs nothing from the server's wiring.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_infra_providers_agents::AgentDeps;
use litellm_infra_providers_anthropic::{AnthropicDeps, BetaPolicy, SkillsDeps};
use litellm_infra_providers_aws::BedrockDeps;
use litellm_infra_providers_compat::adapter::CompatDeps;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::{GoogleDeps, GoogleNativeDeps};
use litellm_infra_providers_native::cohere::CohereDeps;
use litellm_infra_providers_native::ollama::OllamaDeps;
use litellm_infra_providers_native::rest::RestDeps;
use litellm_infra_providers_openai::OpenAiDeps;
use litellm_infra_tokenizer::builtin_names;
use litellm_ports::passthrough::{FaultKind, UpstreamFault};
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, NoBetaPlacements, Provider,
    ProviderId, ProviderPorts, ProviderRegistry,
};

use super::wire::{FixedClock, RealCatalog, ScriptedDialer, Ulids, http, loopback};

pub(super) fn compat_deps() -> CompatDeps {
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

fn ollama_deps() -> OllamaDeps {
    OllamaDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
    }
}

fn cohere_deps() -> CohereDeps {
    CohereDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
    }
}

fn riva_deps() -> litellm_infra_providers_media::riva::RivaDeps {
    litellm_infra_providers_media::riva::RivaDeps {
        resolver: Arc::new(litellm_infra_http::SystemResolver),
        global_policy: loopback(),
        proxy_required: false,
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
    }
}

fn rest_deps() -> RestDeps {
    RestDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
    }
}

fn agents_deps() -> AgentDeps {
    AgentDeps {
        http: http(),
        global_policy: loopback(),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        prices: Arc::new(RealCatalog),
    }
}

fn sockets() -> Arc<ScriptedDialer> {
    ScriptedDialer::with(Err(UpstreamFault {
        kind: FaultKind::Connect,
        sent: false,
    }))
}

fn every_family(specs: &SpecSet) -> Vec<ProviderPorts> {
    let deps = compat_deps();
    let google = GoogleDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 100,
        extra_token_hosts: Vec::new(),
    };
    let google_native = GoogleNativeDeps {
        http: http(),
        global_policy: loopback(),
        sockets: sockets(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
    };
    let anthropic = AnthropicDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        betas: BetaPolicy::new([]),
        estimate_margin_permille: 100,
    };
    let skills = SkillsDeps {
        http: http(),
        global_policy: loopback(),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
    };
    let openai = OpenAiDeps {
        http: http(),
        global_policy: loopback(),
        sockets: sockets(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
    };
    let bedrock = BedrockDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    };
    [
        litellm_infra_providers_native::all(ollama_deps(), cohere_deps(), rest_deps()),
        litellm_infra_providers_media::all(riva_deps()),
        litellm_infra_providers_agents::all(agents_deps()),
        litellm_infra_providers_anthropic::all(anthropic, skills),
        litellm_infra_providers_openai::all(&deps, openai).unwrap(),
        litellm_infra_providers_google::all(google, google_native, Arc::new(NoBetaPlacements)),
        litellm_infra_providers_aws::all(bedrock, Arc::new(NoBetaPlacements)).unwrap(),
        litellm_infra_providers_azure_ai::all(&deps, Arc::new(NoBetaPlacements)).unwrap(),
        litellm_infra_providers_compat::all(&deps, specs).unwrap(),
    ]
    .concat()
}

pub(super) fn builtin_specs() -> SpecSet {
    SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap()
}

fn ids(registry: &ProviderRegistry) -> BTreeSet<String> {
    registry.ids().map(|id| id.0.clone()).collect()
}

#[test]
fn the_family_crates_register_every_native_provider_and_every_compat_spec() {
    let specs = builtin_specs();
    let registry = ProviderRegistry::new(every_family(&specs)).unwrap();
    let native = [
        litellm_infra_providers_agents::a2a::PROVIDER_ID,
        litellm_infra_providers_agents::platforms::LANGGRAPH_ID,
        litellm_infra_providers_agents::platforms::LANGFLOW_ID,
        litellm_infra_providers_agents::platforms::DATABRICKS_AGENT_ID,
        litellm_infra_providers_agents::microsoft_365_copilot::PROVIDER_ID,
        litellm_infra_providers_native::ollama::PROVIDER_ID,
        litellm_infra_providers_native::manus::PROVIDER_ID,
        litellm_infra_providers_native::cohere::PROVIDER_ID,
        litellm_infra_providers_native::petals::PROVIDER_ID,
        litellm_infra_providers_native::reducto::PROVIDER_ID,
        litellm_infra_providers_native::replicate::PROVIDER_ID,
        litellm_infra_providers_native::triton::PROVIDER_ID,
        litellm_infra_providers_native::nlp_cloud::PROVIDER_ID,
        litellm_infra_providers_native::predibase::PROVIDER_ID,
        litellm_infra_providers_native::oci::PROVIDER_ID,
        litellm_infra_providers_native::sagemaker::PROVIDER_ID,
        litellm_infra_providers_native::sap::PROVIDER_ID,
        litellm_infra_providers_native::scaledown::PROVIDER_ID,
        litellm_infra_providers_native::watsonx::PROVIDER_ID,
        litellm_infra_providers_native::watsonx::TEXT_PROVIDER_ID,
        litellm_infra_providers_native::gigachat::PROVIDER_ID,
        litellm_infra_providers_media::riva::PROVIDER_ID,
        litellm_infra_providers_anthropic::PROVIDER_ID,
        litellm_infra_providers_openai::OPENAI_ID,
        litellm_infra_providers_openai::AZURE_ID,
        litellm_infra_providers_openai::PG_VECTOR_ID,
        litellm_infra_providers_google::gemini::PROVIDER_ID,
        litellm_infra_providers_google::vertex::PROVIDER_ID,
        litellm_infra_providers_google::agent_engine::PROVIDER_ID,
        litellm_infra_providers_aws::PROVIDER_ID,
        litellm_infra_providers_aws::POLLY_ID,
        litellm_infra_providers_aws::DECIDER_ID,
        litellm_infra_providers_aws::AGENTCORE_ID,
        litellm_infra_providers_aws::TEXTRACT_ID,
        litellm_infra_providers_aws::SAGEMAKER_CHAT_ID,
        litellm_infra_providers_aws::SAGEMAKER_NOVA_ID,
        litellm_infra_providers_aws::S3_VECTORS_ID,
        litellm_infra_providers_azure_ai::PROVIDER_ID,
        litellm_infra_providers_azure_ai::agents::PROVIDER_ID,
    ];
    let compat = specs.iter().map(|spec| spec.spec().id.as_str());
    let expected: BTreeSet<String> = native
        .into_iter()
        .chain(compat)
        .map(str::to_owned)
        .collect();
    assert!(expected.len() > native.len());
    assert_eq!(ids(&registry), expected);
}

/// The server's AWS token source serves a stored `aws` credential to the providers of
/// `SIGNED_PROVIDERS` (and sagemaker); an AWS adapter missing from it, as `strands_decider` once
/// was, refuses every stored AWS credential of its deployments.
#[test]
fn every_adapter_of_the_aws_crate_takes_a_stored_aws_credential() {
    let bedrock = BedrockDeps {
        http: http(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    };
    let registered: BTreeSet<String> =
        litellm_infra_providers_aws::all(bedrock, Arc::new(NoBetaPlacements))
            .unwrap()
            .iter()
            .map(|ports| ports.provider().id().0)
            .collect();
    let signed: BTreeSet<String> = litellm_infra_providers_aws::SIGNED_PROVIDERS
        .iter()
        .map(|id| (*id).to_owned())
        .collect();
    assert_eq!(registered, signed);
    assert!(signed.contains(litellm_infra_providers_aws::DECIDER_ID));
}

fn assembled() -> ProviderRegistry {
    ProviderRegistry::new(every_family(&builtin_specs())).unwrap()
}

fn ports_of(registry: &ProviderRegistry, id: &str) -> ProviderPorts {
    registry.get(&ProviderId(id.to_owned())).unwrap().clone()
}

#[test]
fn openai_and_azure_serve_chat_and_their_endpoint_families() {
    let registry = assembled();
    for id in [
        litellm_infra_providers_openai::OPENAI_ID,
        litellm_infra_providers_openai::AZURE_ID,
    ] {
        let ports = ports_of(&registry, id);
        assert!(ports.chat.is_some(), "{id} chat");
        assert!(ports.families.images.is_some(), "{id} images");
    }
}

#[test]
fn anthropic_serves_messages_and_skills_and_gemini_its_generate_content() {
    let registry = assembled();
    let anthropic = ports_of(&registry, litellm_infra_providers_anthropic::PROVIDER_ID);
    assert!(anthropic.messages.is_some());
    assert!(anthropic.families.skills.is_some());
    let gemini = ports_of(
        &registry,
        litellm_infra_providers_google::gemini::PROVIDER_ID,
    );
    assert!(gemini.chat.is_some());
    assert!(gemini.families.gemini_generate.is_some());
}

struct Another;

impl Provider for Another {
    fn id(&self) -> ProviderId {
        ProviderId("another_native".to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        litellm_test_suite::stubs::no_capabilities()
    }
}

impl CostBoundProvider for Another {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

#[test]
fn a_second_native_adapter_registers_without_touching_server_providers() {
    let mut ports = litellm_infra_providers_native::all(ollama_deps(), cohere_deps(), rest_deps());
    ports.push(ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: Default::default(),
        bound: Arc::new(Another),
    });
    let registry = ProviderRegistry::new(ports).unwrap();
    assert_eq!(
        ids(&registry),
        BTreeSet::from([
            litellm_infra_providers_native::ollama::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::cohere::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::manus::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::petals::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::replicate::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::triton::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::nlp_cloud::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::predibase::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::oci::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::sagemaker::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::sap::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::scaledown::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::watsonx::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::watsonx::TEXT_PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::gigachat::PROVIDER_ID.to_owned(),
            litellm_infra_providers_native::reducto::PROVIDER_ID.to_owned(),
            "another_native".to_owned(),
        ])
    );
    assert!(
        registry
            .get(&ProviderId("another_native".to_owned()))
            .is_some()
    );
}

#[test]
fn every_declared_alias_resolves_to_the_adapter_it_stands_for() {
    use litellm_app::providers::aliases::{AliasTable, Declared, builtin_aliases};
    let specs = builtin_specs();
    let from_specs = specs.iter().map(|spec| Declared {
        provider: ProviderId(spec.spec().id.clone()),
        aliases: spec.spec().aliases.clone(),
        variants: Default::default(),
    });
    let table = AliasTable::from_adapters(builtin_aliases().into_iter().chain(from_specs)).unwrap();
    let registry = assembled().with_aliases(table.providers()).unwrap();
    let expected = [
        ("aiohttp_openai", litellm_infra_providers_openai::OPENAI_ID),
        (
            "text-completion-openai",
            litellm_infra_providers_openai::OPENAI_ID,
        ),
        ("azure_text", litellm_infra_providers_openai::AZURE_ID),
        (
            "cohere_chat",
            litellm_infra_providers_native::cohere::PROVIDER_ID,
        ),
        (
            "ollama_chat",
            litellm_infra_providers_native::ollama::PROVIDER_ID,
        ),
        ("vllm", "hosted_vllm"),
        ("ai21_chat", "ai21"),
        ("custom_openai", "openai_like"),
        (
            litellm_infra_providers_azure_ai::agents::ALIAS,
            litellm_infra_providers_azure_ai::agents::PROVIDER_ID,
        ),
        (
            litellm_infra_providers_google::agent_engine::ALIAS,
            litellm_infra_providers_google::agent_engine::PROVIDER_ID,
        ),
    ];
    for (alias, id) in expected {
        let ports = registry.resolve(alias).unwrap();
        assert_eq!(ports.provider().id(), ProviderId(id.to_owned()), "{alias}");
        assert!(
            registry.get(&ProviderId(alias.to_owned())).is_none(),
            "{alias}"
        );
    }
}
