use std::collections::BTreeMap;

use litellm_domain::ids::{ContainerId, DeploymentId, McpServerId, McpToolId, ModelGroupId};
use litellm_domain::money::Quantity;
use litellm_domain::resource::TargetRef;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::normalize::*;
use litellm_domain::usage::{
    GuardrailUnitName, ImageQuality, ImageSize, RegionClass, SearchTier, ServerToolKind,
    ServiceTier, ServiceUnit, StorageKind, Usage, UsageSource, VideoResolution,
};
use serde_json::json;
use ulid::Ulid;

fn load<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let v =
        litellm_test_suite::read_json(&litellm_test_suite::fixture_path(&format!("usage/{name}")))
            .unwrap();
    assert!(
        v["_source"]
            .as_str()
            .unwrap()
            .starts_with("tests/integration/cost_calculation/cases/")
    );
    serde_json::from_value(v["usage"].clone()).unwrap()
}

fn u(f: impl FnOnce(&mut Usage)) -> Usage {
    let mut x = Usage {
        requests: 1,
        ..Default::default()
    };
    f(&mut x);
    x
}

fn parse<T: serde::de::DeserializeOwned>(v: serde_json::Value) -> T {
    serde_json::from_value(v).unwrap()
}

#[test]
fn anthropic_rows() {
    assert_eq!(
        load::<AnthropicUsage>("anthropic_cache_write_5m.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 512;
            x.cache_write_5m = 9216;
            x.output_text = 350;
        })
    );
    assert_eq!(
        load::<AnthropicUsage>("anthropic_cache_write_1h.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 512;
            x.cache_write_5m = 2048;
            x.cache_write_1h = 7168;
            x.output_text = 350;
        })
    );
    assert_eq!(
        load::<AnthropicUsage>("anthropic_cache_read.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 640;
            x.cache_read = 12288;
            x.output_text = 380;
        })
    );
    assert_eq!(
        load::<AnthropicUsage>("anthropic_priority.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 1840;
            x.output_text = 412;
            x.service_tier = ServiceTier::Priority;
        })
    );
}

#[test]
fn anthropic_total_without_breakdown_counts_as_5m() {
    let a: AnthropicUsage = parse(json!({
        "input_tokens": 5, "output_tokens": 6, "cache_creation_input_tokens": 700
    }));
    assert_eq!(
        a.normalize().unwrap(),
        u(|x| {
            x.input_uncached = 5;
            x.output_text = 6;
            x.cache_write_5m = 700;
        })
    );
}

#[test]
fn anthropic_service_tier_strings() {
    for (s, tier) in [
        ("batch", ServiceTier::Batch),
        ("flex", ServiceTier::Flex),
        ("standard", ServiceTier::Standard),
    ] {
        let a: AnthropicUsage =
            parse(json!({"input_tokens": 1, "output_tokens": 1, "service_tier": s}));
        assert_eq!(a.normalize().unwrap().service_tier, tier);
    }
    let nulls: AnthropicUsage = parse(json!({
        "input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": null, "service_tier": null
    }));
    let n = nulls.normalize().unwrap();
    assert_eq!((n.cache_read, n.service_tier), (0, ServiceTier::Standard));
}

#[test]
fn openai_subtracts_cached_and_reasoning() {
    assert_eq!(
        load::<OpenAiChatUsage>("openai_chat_reasoning.json")
            .normalize(None)
            .unwrap(),
        u(|x| {
            x.input_uncached = 1240;
            x.output_text = 560;
            x.output_reasoning = 3480;
        })
    );
    assert_eq!(
        load::<OpenAiResponsesUsage>("openai_responses_cached.json")
            .normalize(None)
            .unwrap(),
        u(|x| {
            x.input_uncached = 640;
            x.cache_read = 12288;
            x.output_text = 380;
        })
    );
}

#[test]
fn gemini_bedrock_deepseek_cohere_rows() {
    assert_eq!(
        load::<GeminiUsageMetadata>("gemini_cached.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 640;
            x.cache_read = 12288;
            x.output_text = 380;
        })
    );
    assert_eq!(
        load::<GeminiUsageMetadata>("gemini_thoughts.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 1240;
            x.output_text = 560;
            x.output_reasoning = 3480;
        })
    );
    assert_eq!(
        load::<BedrockConverseUsage>("bedrock_converse_cache_read.json")
            .normalize(CacheWriteTtl::FiveMinutes)
            .unwrap(),
        u(|x| {
            x.input_uncached = 640;
            x.cache_read = 12288;
            x.output_text = 380;
        })
    );
    assert_eq!(
        load::<BedrockConverseUsage>("bedrock_converse_cache_write.json")
            .normalize(CacheWriteTtl::FiveMinutes)
            .unwrap(),
        u(|x| {
            x.input_uncached = 512;
            x.cache_write_5m = 9216;
            x.output_text = 350;
        })
    );
    assert_eq!(
        load::<DeepSeekUsage>("deepseek_cache_hit.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 640;
            x.cache_read = 1200;
            x.output_text = 412;
        })
    );
    assert_eq!(
        load::<CohereBilledUnits>("cohere_embed_billed_units.json")
            .normalize()
            .unwrap(),
        u(|x| {
            x.input_uncached = 11;
        })
    );
}

#[test]
fn bedrock_cache_write_follows_request_ttl() {
    let b = load::<BedrockConverseUsage>("bedrock_converse_cache_write.json");
    let one_hour = b.normalize(CacheWriteTtl::OneHour).unwrap();
    assert_eq!(one_hour.cache_write_1h, 9216);
    assert_eq!(one_hour.cache_write_5m, 0);
}

#[test]
fn deepseek_reasoning_follows_openai_chat_rule() {
    let ds: DeepSeekUsage = parse(json!({
        "prompt_tokens": 10, "completion_tokens": 9, "prompt_cache_hit_tokens": 4,
        "prompt_cache_miss_tokens": 6, "completion_tokens_details": {"reasoning_tokens": 3}
    }));
    assert_eq!(
        ds.normalize().unwrap(),
        u(|x| {
            x.input_uncached = 6;
            x.cache_read = 4;
            x.output_text = 6;
            x.output_reasoning = 3;
        })
    );
    let bad: DeepSeekUsage = parse(json!({
        "prompt_tokens": 1, "completion_tokens": 2,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1,
        "completion_tokens_details": {"reasoning_tokens": 3}
    }));
    assert_eq!(
        bad.normalize(),
        Err(UsageError::ReasoningExceedsCompletion {
            completion: 2,
            reasoning: 3
        })
    );
}

#[test]
fn inconsistent_reports_are_errors() {
    // §6.4 subtraction-rule boundaries (rule inputs, not provider payloads)
    let bad: OpenAiChatUsage = parse(json!(
        {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 11}}));
    assert_eq!(
        bad.normalize(None),
        Err(UsageError::CachedExceedsPrompt {
            prompt: 10,
            cached: 11
        })
    );
    let ds: DeepSeekUsage = parse(json!(
        {"prompt_tokens": 1840, "completion_tokens": 1, "prompt_cache_hit_tokens": 1200, "prompt_cache_miss_tokens": 600}));
    assert_eq!(
        ds.normalize(),
        Err(UsageError::HitMissMismatch {
            prompt: 1840,
            hit: 1200,
            miss: 600
        })
    );
    let r: OpenAiChatUsage = parse(json!(
        {"prompt_tokens": 1, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 6}}));
    assert_eq!(
        r.normalize(None),
        Err(UsageError::ReasoningExceedsCompletion {
            completion: 5,
            reasoning: 6
        })
    );
    let resp: OpenAiResponsesUsage = parse(json!(
        {"input_tokens": 1, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 2}}));
    assert_eq!(
        resp.normalize(None),
        Err(UsageError::CachedExceedsPrompt {
            prompt: 1,
            cached: 2
        })
    );
    let g: GeminiUsageMetadata = parse(json!(
        {"promptTokenCount": 1, "cachedContentTokenCount": 2}));
    assert_eq!(
        g.normalize(),
        Err(UsageError::CachedExceedsPrompt {
            prompt: 1,
            cached: 2
        })
    );
}

#[test]
fn deepseek_hit_plus_miss_overflow_is_error() {
    let ds: DeepSeekUsage = parse(json!({
        "prompt_tokens": 1, "completion_tokens": 1,
        "prompt_cache_hit_tokens": u64::MAX, "prompt_cache_miss_tokens": 1
    }));
    assert_eq!(ds.normalize(), Err(UsageError::Overflow));
}

#[test]
fn prompt_total_sums_input_side_fields_and_fails_closed() {
    let usage = Usage {
        input_uncached: 1,
        cache_read: 2,
        cache_write_5m: 4,
        cache_write_1h: 8,
        cache_write_12h: 16,
        audio_in: 32,
        image_in: 64,
        video_in: 128,
        cache_read_audio: 256,
        cache_read_image: 512,
        output_text: 1000,
        output_reasoning: 1000,
        audio_out: 1000,
        image_out: 1000,
        citation: 1000,
        ..Default::default()
    };
    assert_eq!(usage.prompt_total(), Ok(1023));
    let overflow = Usage {
        input_uncached: u64::MAX,
        cache_read: 1,
        ..Default::default()
    };
    assert_eq!(overflow.prompt_total(), Err(UsageError::Overflow));
}

#[test]
fn defaults_and_vocabulary() {
    let d = Usage::default();
    assert_eq!(d.service_tier, ServiceTier::Standard);
    assert_eq!(d.usage_source, UsageSource::Upstream);
    assert_eq!(d.region_class, None);
    assert_eq!(d.requests, 0);
    assert!(d.service.is_empty() && d.server_tool_calls.is_empty());

    let mut with_service = Usage {
        region_class: Some(RegionClass::Eu),
        usage_source: UsageSource::Estimated,
        ..Default::default()
    };
    with_service.server_tool_calls.insert(
        ServerToolKind::WebSearch {
            tier: SearchTier::High,
        },
        2,
    );
    with_service
        .server_tool_calls
        .insert(ServerToolKind::GoogleMaps, 1);
    with_service.service.insert(
        ServiceUnit::ImageCount {
            size: ImageSize::new("1024x1024"),
            quality: ImageQuality::new("hd"),
        },
        Quantity::from_u64(3),
    );
    with_service.service.insert(
        ServiceUnit::VideoOutSeconds {
            resolution: VideoResolution::new("720p"),
        },
        Quantity::from_u64(5),
    );
    with_service.service.insert(
        ServiceUnit::GuardrailUnits {
            unit: GuardrailUnitName::new("topicPolicyUnits"),
        },
        Quantity::from_u64(1),
    );
    with_service.service.insert(
        ServiceUnit::SearchQueries { tier: None },
        Quantity::from_u64(1),
    );
    with_service.service.insert(
        ServiceUnit::StorageGbDays {
            kind: StorageKind::Container,
        },
        Quantity::from_u64(1),
    );
    assert_eq!(with_service.service.len(), 5);
    assert_eq!(ImageSize::new("1024x1024").as_str(), "1024x1024");
    assert_eq!(ImageQuality::new("hd").as_str(), "hd");
    assert_eq!(VideoResolution::new("720p").as_str(), "720p");
    assert_eq!(GuardrailUnitName::new("u").as_str(), "u");
}

#[test]
fn usage_detail_variants_hold_their_payloads() {
    let group = ModelGroupId::new(Ulid::from_parts(1, 1));
    let dep = DeploymentId::new(Ulid::from_parts(1, 2));
    let llm = UsageDetail::Llm {
        requested_group: group,
        served_group: group,
        deployment: dep,
        provider: "anthropic".to_owned(),
        captured_model: None,
        usage: Usage::default(),
        cache_hit: false,
    };
    let svc = UsageDetail::Service {
        family: EndpointFamily::Embeddings,
        target: TargetRef::ModelGroup(group),
        deployment: Some(dep),
        provider: "cohere".to_owned(),
        usage: Usage::default(),
    };
    let tool = UsageDetail::Tool {
        mcp_server: McpServerId::new(Ulid::from_parts(1, 3)),
        tool: McpToolId::new(Ulid::from_parts(1, 4)),
        calls: 2,
    };
    let storage = UsageDetail::Storage {
        resource: ContainerId::new(Ulid::from_parts(1, 5)),
        day: jiff::civil::date(2026, 11, 1),
        usage: Usage::default(),
    };
    assert_ne!(llm, svc);
    assert_ne!(tool, storage);
    let families: BTreeMap<EndpointFamily, ()> = [
        (EndpointFamily::Chat, ()),
        (EndpointFamily::AssistantRuns, ()),
    ]
    .into();
    assert_eq!(families.len(), 2);
}

/// D6: the PTU accrual family is persisted as `provisioned` and reads back as itself.
#[test]
fn provisioned_family_name_roundtrips() {
    let name = serde_json::to_value(EndpointFamily::Provisioned).unwrap();
    assert_eq!(name, json!("provisioned"));
    assert_eq!(
        serde_json::from_value::<EndpointFamily>(name).unwrap(),
        EndpointFamily::Provisioned
    );
    assert_ne!(
        serde_json::to_value(EndpointFamily::Chat).unwrap(),
        json!("provisioned")
    );
}

// The negative cases below are the real fixtures (or minimal rule inputs derived
// from them) with a field removed or altered.

fn fixture_json(name: &str) -> serde_json::Value {
    litellm_test_suite::read_json(&litellm_test_suite::fixture_path(&format!("usage/{name}")))
        .unwrap()["usage"]
        .clone()
}

#[test]
fn unknown_service_tier_is_an_error() {
    let mut v = fixture_json("anthropic_priority.json");
    v["service_tier"] = json!("priority_plus");
    let a: AnthropicUsage = parse(v);
    assert_eq!(
        a.normalize(),
        Err(UsageError::UnknownServiceTier("priority_plus".to_owned()))
    );
    let mut g = fixture_json("gemini_cached.json");
    g["serviceTier"] = json!("turbo");
    let g: GeminiUsageMetadata = parse(g);
    assert_eq!(
        g.normalize(),
        Err(UsageError::UnknownServiceTier("turbo".to_owned()))
    );
}

#[test]
fn gemini_service_tier_strings() {
    for (s, tier) in [
        ("standard", ServiceTier::Standard),
        ("flex", ServiceTier::Flex),
        ("priority", ServiceTier::Priority),
    ] {
        let mut g = fixture_json("gemini_cached.json");
        g["serviceTier"] = json!(s);
        let g: GeminiUsageMetadata = parse(g);
        assert_eq!(g.normalize().unwrap().service_tier, tier);
    }
    let mut g = fixture_json("gemini_cached.json");
    g.as_object_mut().unwrap().remove("serviceTier");
    let g: GeminiUsageMetadata = parse(g);
    assert_eq!(g.normalize().unwrap().service_tier, ServiceTier::Standard);
}

#[test]
fn anthropic_cache_write_breakdown_must_match_total() {
    let mut v = fixture_json("anthropic_cache_write_1h.json");
    v["cache_creation_input_tokens"] = json!(9000);
    let a: AnthropicUsage = parse(v);
    assert_eq!(
        a.normalize(),
        Err(UsageError::CacheWriteMismatch {
            total: 9000,
            five_m: 2048,
            one_h: 7168
        })
    );
    let empty: AnthropicUsage = parse(json!({
        "input_tokens": 1, "output_tokens": 1,
        "cache_creation_input_tokens": 5, "cache_creation": {}
    }));
    assert_eq!(
        empty.normalize(),
        Err(UsageError::CacheWriteMismatch {
            total: 5,
            five_m: 0,
            one_h: 0
        })
    );
    let overflow: AnthropicUsage = parse(json!({
        "input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 1,
        "cache_creation": {"ephemeral_5m_input_tokens": u64::MAX, "ephemeral_1h_input_tokens": 1}
    }));
    assert_eq!(overflow.normalize(), Err(UsageError::Overflow));
    let no_total: AnthropicUsage = parse(json!({
        "input_tokens": 1, "output_tokens": 1,
        "cache_creation": {"ephemeral_5m_input_tokens": 3, "ephemeral_1h_input_tokens": 4}
    }));
    let n = no_total.normalize().unwrap();
    assert_eq!((n.cache_write_5m, n.cache_write_1h), (3, 4));
}

fn without(name: &str, field: &str) -> serde_json::Value {
    let mut v = fixture_json(name);
    v.as_object_mut().unwrap().remove(field);
    v
}

#[test]
fn missing_core_counts_are_errors_not_zero() {
    let missing = |f: &'static str| Err(UsageError::MissingField(f));
    assert_eq!(
        parse::<AnthropicUsage>(json!({})).normalize(),
        missing("input_tokens")
    );
    assert_eq!(
        parse::<AnthropicUsage>(without("anthropic_cache_read.json", "output_tokens")).normalize(),
        missing("output_tokens")
    );
    assert_eq!(
        parse::<OpenAiChatUsage>(json!({})).normalize(None),
        missing("prompt_tokens")
    );
    assert_eq!(
        parse::<OpenAiChatUsage>(without("openai_chat_reasoning.json", "completion_tokens"))
            .normalize(None),
        missing("completion_tokens")
    );
    assert_eq!(
        parse::<OpenAiResponsesUsage>(json!({})).normalize(None),
        missing("input_tokens")
    );
    assert_eq!(
        parse::<OpenAiResponsesUsage>(without("openai_responses_cached.json", "output_tokens"))
            .normalize(None),
        missing("output_tokens")
    );
    assert_eq!(
        parse::<DeepSeekUsage>(json!({})).normalize(),
        missing("prompt_tokens")
    );
    assert_eq!(
        parse::<DeepSeekUsage>(without("deepseek_cache_hit.json", "completion_tokens")).normalize(),
        missing("completion_tokens")
    );
    assert_eq!(
        parse::<GeminiUsageMetadata>(json!({})).normalize(),
        missing("promptTokenCount")
    );
    assert_eq!(
        parse::<CohereBilledUnits>(json!({})).normalize(),
        missing("input_tokens")
    );
    assert_eq!(
        parse::<BedrockConverseUsage>(json!({})).normalize(CacheWriteTtl::FiveMinutes),
        missing("inputTokens")
    );
    assert_eq!(
        parse::<BedrockConverseUsage>(without("bedrock_converse_cache_read.json", "outputTokens"))
            .normalize(CacheWriteTtl::FiveMinutes),
        missing("outputTokens")
    );
}

#[test]
fn gemini_omitted_candidates_count_is_zero_output() {
    // Python reference reads usageMetadata.get("candidatesTokenCount", 0): Gemini omits zero fields.
    let g: GeminiUsageMetadata = parse(without("gemini_cached.json", "candidatesTokenCount"));
    assert_eq!(g.normalize().unwrap().output_text, 0);
}

/// xAI counts reasoning tokens beside the output. Source: the Responses example of
/// https://docs.x.ai/docs/api-reference (input 32 with 8 cached, output 9, reasoning 110, total
/// 151), read 2026-11-06, doc example, not recorded. The chat rows apply the same accounting.
/// Each row is (prompt, cached, output, reasoning, total) and the billed meters must add up to
/// the upstream total, so a token class that is not billed fails the row.
#[test]
fn xai_reasoning_tokens_are_billed_beside_the_output() {
    let rows: [(u64, u64, u64, u64, Option<u64>); 6] = [
        (32, 8, 9, 110, Some(151)),
        (10, 0, 20, 0, Some(30)),
        (100, 40, 5, 0, Some(105)),
        (10, 0, 20, 50, Some(80)),
        (10, 0, 70, 50, Some(80)),
        (10, 0, 20, 50, None),
    ];
    let expected: [(u64, u64, u64, u64); 6] = [
        (24, 8, 9, 110),
        (10, 0, 20, 0),
        (60, 40, 5, 0),
        (10, 0, 20, 50),
        (10, 0, 20, 50),
        (10, 0, 20, 50),
    ];
    for ((prompt, cached, output, reasoning, total), (uncached, read, text, thought)) in
        rows.into_iter().zip(expected)
    {
        let mut chat = json!({
            "prompt_tokens": prompt, "completion_tokens": output,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning}
        });
        let mut responses = json!({
            "input_tokens": prompt, "output_tokens": output,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens_details": {"reasoning_tokens": reasoning}
        });
        if let Some(total) = total {
            chat["total_tokens"] = json!(total);
            responses["total_tokens"] = json!(total);
        }
        let want = u(|x| {
            x.input_uncached = uncached;
            x.cache_read = read;
            x.output_text = text;
            x.output_reasoning = thought;
        });
        let case = format!("{prompt} {cached} {output} {reasoning} {total:?}");
        assert_eq!(
            parse::<XaiChatUsage>(chat).normalize().unwrap(),
            want,
            "{case}"
        );
        assert_eq!(
            parse::<XaiResponsesUsage>(responses).normalize().unwrap(),
            want,
            "{case}"
        );
        if let Some(total) = total {
            let billed =
                want.input_uncached + want.cache_read + want.output_text + want.output_reasoning;
            assert_eq!(billed, total, "{case}: every token of the total is billed");
        }
    }
}

#[test]
fn xai_usage_with_a_total_that_fits_neither_accounting_is_refused() {
    let usage: XaiChatUsage = parse(json!({
        "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 99,
        "completion_tokens_details": {"reasoning_tokens": 50}
    }));
    assert_eq!(
        usage.normalize(),
        Err(UsageError::XaiTotalMismatch {
            prompt: 10,
            output: 20,
            reasoning: 50,
            total: 99
        })
    );
    let no_reasoning: XaiChatUsage = parse(json!({
        "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 99
    }));
    assert!(
        no_reasoning.normalize().is_ok(),
        "no reasoning, nothing to reconcile"
    );
    assert_eq!(
        parse::<XaiChatUsage>(json!({"completion_tokens": 1})).normalize(),
        Err(UsageError::MissingField("prompt_tokens"))
    );
}
