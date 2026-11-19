//! Agent card rules (§8.23.7): the A2A 0.3 and 1.0 shapes differ in where the endpoint is declared,
//! so converting moves the endpoint fields and leaves every other field as it is.
//!
//! 0.3 declares `url`, `preferredTransport`, `additionalInterfaces` and
//! `supportsAuthenticatedExtendedCard`. 1.0 declares `supportedInterfaces` and
//! `capabilities.extendedAgentCard`. Lowering to 0.3 never re-exposes `additionalInterfaces`, so a
//! backend address that was dropped from a served card cannot come back.

use serde_json::{Map, Value, json};

const DEFAULT_BINDING: &str = "JSONRPC";

fn interface(url: &str, binding: Option<&Value>, protocol_version: &str) -> Value {
    json!({
        "url": url,
        "protocolBinding": binding.and_then(Value::as_str).unwrap_or(DEFAULT_BINDING),
        "protocolVersion": protocol_version,
    })
}

fn lifted_interfaces(card: &mut Map<String, Value>) -> Vec<Value> {
    let primary = card.remove("url");
    let transport = card.remove("preferredTransport");
    let additional = card.remove("additionalInterfaces");
    let primary = primary
        .as_ref()
        .and_then(Value::as_str)
        .map(|url| interface(url, transport.as_ref(), "1.0"));
    let additional = additional
        .as_ref()
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let url = entry.get("url")?.as_str()?;
            Some(interface(url, entry.get("transport"), "1.0"))
        });
    primary.into_iter().chain(additional).collect()
}

pub fn convert_0_3_to_1_0(card: &Value) -> Value {
    let Some(source) = card.as_object() else {
        return card.clone();
    };
    let mut out = source.clone();
    let interfaces = lifted_interfaces(&mut out);
    if !out.contains_key("supportedInterfaces") && !interfaces.is_empty() {
        out.insert("supportedInterfaces".to_owned(), Value::Array(interfaces));
    }
    if let Some(extended) = out.remove("supportsAuthenticatedExtendedCard") {
        let capabilities = out
            .entry("capabilities")
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(capabilities) = capabilities.as_object_mut() {
            capabilities.insert("extendedAgentCard".to_owned(), extended);
        }
    }
    out.insert(
        "protocolVersion".to_owned(),
        Value::String("1.0".to_owned()),
    );
    Value::Object(out)
}

pub fn convert_1_0_to_0_3(card: &Value) -> Value {
    let Some(source) = card.as_object() else {
        return card.clone();
    };
    let mut out = source.clone();
    out.remove("additionalInterfaces");
    let first = out
        .remove("supportedInterfaces")
        .and_then(|interfaces| interfaces.as_array().and_then(|list| list.first().cloned()));
    if let Some(first) = first {
        if let Some(url) = first.get("url").and_then(Value::as_str) {
            out.insert("url".to_owned(), Value::String(url.to_owned()));
        }
        if let Some(binding) = first.get("protocolBinding").and_then(Value::as_str) {
            out.insert(
                "preferredTransport".to_owned(),
                Value::String(binding.to_owned()),
            );
        }
    }
    let extended = out
        .get_mut("capabilities")
        .and_then(Value::as_object_mut)
        .and_then(|capabilities| capabilities.remove("extendedAgentCard"));
    if let Some(extended) = extended {
        out.insert("supportsAuthenticatedExtendedCard".to_owned(), extended);
    }
    out.insert(
        "protocolVersion".to_owned(),
        Value::String("0.3".to_owned()),
    );
    Value::Object(out)
}

/// Points the card at the gateway: the top-level `url` and the first supported interface.
pub fn rewrite_url(card: &Value, gateway_url: &str) -> Value {
    let Some(source) = card.as_object() else {
        return card.clone();
    };
    let mut out = source.clone();
    out.insert("url".to_owned(), Value::String(gateway_url.to_owned()));
    if let Some(first) = out
        .get_mut("supportedInterfaces")
        .and_then(Value::as_array_mut)
        .and_then(|interfaces| interfaces.first_mut())
        .and_then(Value::as_object_mut)
    {
        first.insert("url".to_owned(), Value::String(gateway_url.to_owned()));
    }
    Value::Object(out)
}
