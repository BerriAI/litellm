//! The keys outside a protocol type's fields each adapter takes (user ruling 122): a built-in
//! spec takes its parameter matrix, the nested keys its tables declare and the chat cache
//! markers; a native service the keys its implementation reads; nothing else, so the gateway
//! refuses every other key before dispatch.

use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::services::{SERVICE_IMPLS, ServiceImpl as _};
use litellm_infra_providers_compat::spec::{ProviderSpec, SpecError, SpecProtocol};
use litellm_infra_providers_compat::validate::{SpecSet, validate};
use litellm_infra_tokenizer::builtin_names;
use litellm_ports::provider::Protocol;
use serde_json::json;

use super::wire::Target;

const UNKNOWN: [&str; 3] = ["__unknown__", "messages.__unknown__", "tools.__unknown__"];
const CHAT_CACHE_MARKERS: [&str; 2] = ["messages.cache_control", "messages.content.cache_control"];

fn builtin() -> SpecSet {
    SpecSet::builtin(&builtin_names(), &litellm_infra_providers_openai::QUIRKS).unwrap()
}

#[test]
fn every_builtin_spec_takes_no_unknown_key_and_only_declared_nested_keys_on_any_protocol() {
    let set = builtin();
    let mut checked = 0usize;
    for (id, _) in BUILTIN_SPECS {
        let spec = set.get(id).unwrap();
        let target = Target::new(id, "https://upstream.example/v1", "any-model");
        let view = target.view();
        for protocol in Protocol::ALL {
            let accepted = spec.accepted_extra(protocol, &view);
            for key in UNKNOWN {
                assert!(!accepted.contains(key), "{id} {protocol:?} takes {key}");
            }
            let declared = SpecProtocol::ALL
                .into_iter()
                .find(|p| p.protocol() == protocol)
                .and_then(|p| spec.spec().params.table(p))
                .map(|table| table.nested.clone())
                .unwrap_or_default();
            for key in accepted.iter().filter(|key| key.contains('.')) {
                assert!(
                    declared.contains(key) || CHAT_CACHE_MARKERS.contains(&key.as_str()),
                    "{id} {protocol:?} takes the undeclared nested key {key}"
                );
            }
            checked += 1;
        }
    }
    assert_eq!(checked, BUILTIN_SPECS.len() * Protocol::ALL.len());
}

#[test]
fn openai_responses_takes_the_declared_tool_settings_and_no_remote_mcp_server() {
    let set = builtin();
    let spec = set.get("openai").unwrap();
    let target = Target::new("openai", "https://api.openai.com/v1", "gpt-5");
    let accepted = spec.accepted_extra(Protocol::Responses, &target.view());
    assert!(accepted.contains("tools.search_context_size"));
    for pointer in [
        "tools.server_url",
        "tools.authorization",
        "tools.headers",
        "tools.vector_store_ids",
        "tools.container",
        "tools.input_image_mask",
    ] {
        assert!(!accepted.contains(pointer), "{pointer}");
    }
    let chat = spec.accepted_extra(Protocol::Chat, &target.view());
    assert!(chat.contains("messages.cache_control"));
    assert!(chat.contains("tools.custom"));
}

#[test]
fn a_nested_key_below_a_field_the_type_does_not_name_fails_validation() {
    let (_, text) = BUILTIN_SPECS
        .iter()
        .find(|(id, _)| *id == "openai")
        .unwrap();
    let text = text.replace(r#"nested = ["tools.custom"]"#, r#"nested = ["bogus.custom", "tools"]"#);
    let spec = ProviderSpec::from_toml(&text).unwrap();
    let errors = validate(
        spec,
        &Default::default(),
        &builtin_names(),
        &litellm_infra_providers_openai::QUIRKS,
    )
    .unwrap_err();
    for path in ["bogus.custom", "tools"] {
        assert!(
            errors.contains(&SpecError::InvalidNestedKey {
                protocol: SpecProtocol::Chat,
                path: path.to_owned(),
            }),
            "{path}: {errors:?}"
        );
    }
}

#[test]
fn a_native_service_takes_only_the_keys_its_implementation_reads() {
    let speech = SERVICE_IMPLS.get("elevenlabs_speech").unwrap();
    assert!(speech.accepted_extra().contains(&"voice_settings"));
    assert!(!speech.accepted_extra().contains(&"__unknown__"));
    let moderations = SERVICE_IMPLS.get("mistral_moderations").unwrap();
    assert!(moderations.accepted_extra().is_empty());
}

#[test]
fn mistral_moderations_unknown_field_is_refused_and_the_body_is_built_from_typed_fields() {
    let native = SERVICE_IMPLS.get("mistral_moderations").unwrap();
    assert!(
        native
            .request(json!({ "model": "mistral-moderation-latest", "input": "hi", "x": 1 }))
            .is_err()
    );
    let body = native
        .request(json!({ "model": "mistral-moderation-latest", "input": "hi" }))
        .unwrap();
    assert_eq!(
        body,
        json!({ "model": "mistral-moderation-latest", "input": "hi" })
    );
}
