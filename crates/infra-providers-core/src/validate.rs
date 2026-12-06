//! The load-time check of a provider spec (§7.4.3 rules 1–10), shared by the built-in spec test
//! and runtime loading.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use crate::error::ErrorRule;
use globset::{Glob, GlobMatcher};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::UsageMapping;
use litellm_ports::provider::ProtocolSet;
use url::Url;

use crate::params::ParamShape;
use crate::quirks::QuirkRegistry;
use crate::services::ServiceRegistry;
use crate::spec::{
    AuthKind, BaseUrlOverride, ExtraKind, Family, InputSource, JobEnd, KnownIds, MESSAGES_CAP,
    ModelListingKind, ParamTable, ProviderSpec, RuleOverlap, SCHEMA_VERSION, ServiceSpec,
    ServiceUnits, SpecError, SpecProtocol, SpecService, StreamUsage, Trust, UsageSourceSpec,
    ValidatedSpec, spec_hash,
};

/// The built-in local-class specs that may reach a private network (§7.4.2, §8.14).
const LOCAL_SPECS: [&str; 10] = [
    "ollama",
    "lm_studio",
    "xinference",
    "oobabooga",
    "llamafile",
    "docker_model_runner",
    "lemonade",
    "hosted_vllm",
    "infinity",
    "searxng",
];

const FORBIDDEN_STATIC_HEADERS: [&str; 5] = [
    "authorization",
    "api-key",
    "x-api-key",
    "cookie",
    "proxy-authorization",
];

const SECRET_MIN_LEN: usize = 20;
/// Shannon entropy per character above which a long unbroken value is treated as a secret.
const SECRET_MIN_ENTROPY: f64 = 3.8;
const ID_MAX_TAIL: usize = 63;
const GENERATIVE: [SpecProtocol; 4] = [
    SpecProtocol::Chat,
    SpecProtocol::Responses,
    SpecProtocol::Messages,
    SpecProtocol::TextCompletion,
];

/// Checks `spec` against every rule and reports all violations. `known` holds the ids and
/// aliases of the built-in and loaded specs, `tokenizers` the names `infra-tokenizer` builds in,
/// `quirks` the registered hooks.
pub fn validate(
    spec: ProviderSpec,
    known: &KnownIds,
    tokenizers: &[&'static str],
    quirks: &QuirkRegistry,
) -> Result<ValidatedSpec, Vec<SpecError>> {
    let mut errors = Vec::new();
    structure(&spec, known, &mut errors);
    let base_url = url(&spec, &mut errors);
    auth(&spec, &mut errors);
    params(&spec, &mut errors);
    usage(&spec, &mut errors);
    let error_rules = error_rules(&spec, &mut errors);
    settlement(&spec, &mut errors);
    let tokenizer = cost_bound(&spec, tokenizers, &mut errors);
    hooks(&spec, quirks, &mut errors);
    unknown_model_profile(&spec, quirks, &mut errors);
    let rules = model_rules(&spec, &mut errors);
    services(&spec, &mut errors);
    model_listing(&spec, &mut errors);
    let canonical = spec.canonical_toml();
    match (base_url, rules, canonical) {
        (Some(base_url), Some(rules), Ok(canonical)) if errors.is_empty() => Ok(ValidatedSpec {
            hash: spec_hash(&canonical),
            spec,
            base_url,
            overlaps: rules.overlaps,
            endpoint_rules: rules.endpoints,
            param_rules: rules.params,
            error_rules,
            tokenizer,
        }),
        (_, _, canonical) => {
            errors.extend(canonical.err());
            Err(errors)
        }
    }
}

/// `validate` for a spec appended at runtime (§7.4.6): its trust is `unverified` or `attested`
/// and its family `compat_config`, and it may not take a built-in id or alias (`known` holds
/// them). An `unverified` spec is returned as `unattested` does, since what it declares about its
/// output cap is a claim nobody has checked.
pub fn validate_appended(
    spec: ProviderSpec,
    known: &KnownIds,
    tokenizers: &[&'static str],
    quirks: &QuirkRegistry,
) -> Result<ValidatedSpec, Vec<SpecError>> {
    let mut errors = Vec::new();
    if spec.trust == Trust::Builtin {
        errors.push(SpecError::AppendedTrustBuiltin);
    }
    if spec.family != Family::CompatConfig {
        errors.push(SpecError::AppendedHook);
    }
    match validate(spec, known, tokenizers, quirks) {
        Ok(valid) if errors.is_empty() && valid.spec().trust == Trust::Unverified => {
            Ok(valid.unattested())
        }
        Ok(valid) if errors.is_empty() => Ok(valid),
        Ok(_) => Err(errors),
        Err(found) => {
            errors.extend(found);
            Err(errors)
        }
    }
}

fn model_listing(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    let listing = &spec.model_listing;
    if listing.remote_model_info && listing.kind != ModelListingKind::OpenaiModels {
        errors.push(SpecError::RemoteModelInfoWithoutListing);
    }
}

/// The declared services: each resolves a path or is native, is metered in a unit its service can
/// report, streams only where the upstream can, and names a native implementation only if built in.
fn services(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    for (&service, declared) in &spec.services {
        if declared.native.is_none() && service.path(&spec.endpoint.paths).is_none() {
            errors.push(SpecError::ServiceWithoutPath(service));
        }
        if !service.units().contains(&declared.units) {
            errors.push(SpecError::ServiceUnitsNotMetered {
                service,
                units: declared.units,
            });
        }
        match declared.chunk_tokens {
            Some(_)
                if service != SpecService::Rerank
                    || declared.units != ServiceUnits::SearchUnits =>
            {
                errors.push(SpecError::ServiceChunkTokensMisplaced(service));
            }
            Some(0) => errors.push(SpecError::ServiceChunkTokensZero(service)),
            _ => {}
        }
        service_resource_fields(service, declared, errors);
        if declared.stream && !service.streamable() {
            errors.push(SpecError::ServiceNotStreamable(service));
        }
        if declared.native.is_some() && spec.trust != Trust::Builtin {
            errors.push(SpecError::ServiceNativeUntrusted(service));
        }
    }
}

const CONTENT_ID: &str = "{id}";

fn content_path_is_valid(path: &str) -> bool {
    let Some(rest) = path.strip_prefix('/') else {
        return false;
    };
    let segments: Vec<&str> = rest.split('/').collect();
    segments
        .iter()
        .filter(|segment| **segment == CONTENT_ID)
        .count()
        == 1
        && segments.iter().all(|segment| {
            *segment == CONTENT_ID
                || (!segment.is_empty()
                    && !matches!(*segment, "." | "..")
                    && !segment.contains(['{', '}', '?', '#', '%', '\\']))
        })
}

fn service_resource_fields(
    service: SpecService,
    declared: &ServiceSpec,
    errors: &mut Vec<SpecError>,
) {
    let completes = declared
        .status_map
        .values()
        .any(|end| *end == JobEnd::Completed);
    match service {
        SpecService::VideoCreate | SpecService::Batches if !completes => {
            errors.push(SpecError::ServiceStatusMapWithoutCompleted);
        }
        SpecService::VideoCreate | SpecService::Batches => {}
        _ if !declared.status_map.is_empty() => {
            errors.push(SpecError::ServiceStatusMapMisplaced(service));
        }
        _ => {}
    }
    match &declared.content_path {
        Some(_) if !matches!(service, SpecService::Files | SpecService::VideoCreate) => {
            errors.push(SpecError::ServiceContentPathMisplaced(service));
        }
        Some(path) if !content_path_is_valid(path) => {
            errors.push(SpecError::ServiceContentPathInvalid(service));
        }
        _ => {}
    }
}

/// The native implementations `spec` names against `registry`: each must be registered and serve
/// the service it is declared for.
pub fn validate_services(spec: &ProviderSpec, registry: &ServiceRegistry) -> Vec<SpecError> {
    spec.services
        .iter()
        .filter_map(|(&service, declared)| declared.native.as_ref().map(|native| (service, native)))
        .filter_map(|(service, native)| match registry.get(native.as_str()) {
            None => Some(SpecError::ServiceNativeUnregistered {
                service,
                native: native.clone(),
            }),
            Some(implementation) if implementation.service() != service => {
                Some(SpecError::ServiceNativeMismatch {
                    service,
                    native: native.clone(),
                })
            }
            Some(_) => None,
        })
        .collect()
}

fn valid_id(id: &str) -> bool {
    let mut chars = id.chars();
    let first = chars.next();
    let tail = chars.as_str();
    first.is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && (1..=ID_MAX_TAIL).contains(&tail.len())
        && tail
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Rule 1 (unknown fields are refused by the parser).
fn structure(spec: &ProviderSpec, known: &KnownIds, errors: &mut Vec<SpecError>) {
    if spec.schema_version != SCHEMA_VERSION {
        errors.push(SpecError::UnsupportedSchemaVersion(spec.schema_version));
    }
    if !valid_id(&spec.id) {
        errors.push(SpecError::InvalidId(spec.id.clone()));
    }
    errors.extend(
        spec.aliases
            .iter()
            .filter(|alias| !valid_id(alias))
            .map(|alias| SpecError::InvalidAlias(alias.clone())),
    );
    errors.extend(
        std::iter::once(&spec.id)
            .chain(&spec.aliases)
            .filter(|name| known.contains(name))
            .chain(spec.aliases.iter().filter(|alias| **alias == spec.id))
            .map(|name| SpecError::IdConflict(name.clone())),
    );
}

fn has_placeholder(text: &str) -> bool {
    text.contains(['{', '}'])
}

/// Rule 2.
fn url(spec: &ProviderSpec, errors: &mut Vec<SpecError>) -> Option<Option<Url>> {
    let endpoint = &spec.endpoint;
    let builtin = spec.trust == Trust::Builtin;
    if endpoint.allow_private_network && !(builtin && LOCAL_SPECS.contains(&spec.id.as_str())) {
        errors.push(SpecError::PrivateNetworkNotAllowed);
    }
    let placeholders = endpoint
        .base_url
        .as_deref()
        .map(|base| ("endpoint.base_url".to_owned(), base))
        .into_iter()
        .chain(
            endpoint
                .paths
                .declared()
                .map(|(name, path)| (format!("endpoint.paths.{name}"), path)),
        )
        .chain(endpoint.query.iter().flat_map(|(k, v)| {
            [
                (format!("endpoint.query.{k}"), k.as_str()),
                (format!("endpoint.query.{k}"), v.as_str()),
            ]
        }))
        .chain(
            spec.auth
                .header
                .iter()
                .map(|h| ("auth.header".to_owned(), h.as_str())),
        )
        .filter(|(_, text)| has_placeholder(text))
        .map(|(field, _)| SpecError::Placeholder(field))
        .collect::<BTreeSet<_>>();
    errors.extend(placeholders);
    if spec
        .auth
        .format
        .as_deref()
        .is_some_and(|format| has_placeholder(&format.replace("{key}", "")))
    {
        errors.push(SpecError::Placeholder("auth.format".to_owned()));
    }
    errors.extend(
        endpoint
            .query
            .iter()
            .filter(|(_, v)| secret_like(v))
            .map(|(k, _)| SpecError::SecretLikeValue(format!("endpoint.query.{k}"))),
    );
    let required = endpoint.base_url_override == BaseUrlOverride::Required;
    let text = match (endpoint.base_url.as_deref(), required) {
        (Some(text), false) => text,
        (None, true) => return Some(None),
        (None, false) => {
            errors.push(SpecError::MissingBaseUrl);
            return None;
        }
        (Some(_), true) => {
            errors.push(SpecError::RequiredBaseUrlPinned);
            return None;
        }
    };
    let Ok(base_url) = Url::parse(text) else {
        errors.push(SpecError::InvalidUrl("endpoint.base_url".to_owned()));
        return None;
    };
    let secure = match base_url.scheme() {
        "https" => true,
        "http" => endpoint.allow_private_network && builtin,
        _ => false,
    };
    if !secure {
        errors.push(SpecError::InsecureBaseUrl);
    }
    Some(Some(base_url))
}

fn secret_like(value: &str) -> bool {
    let len = value.chars().count();
    if len < SECRET_MIN_LEN || value.chars().any(char::is_whitespace) {
        return false;
    }
    let counts = value.chars().fold(BTreeMap::new(), |mut counts, c| {
        *counts.entry(c).or_insert(0usize) += 1;
        counts
    });
    let total = len as f64;
    let entropy: f64 = counts
        .values()
        .map(|count| {
            let p = *count as f64 / total;
            -p * p.log2()
        })
        .sum();
    entropy >= SECRET_MIN_ENTROPY
}

/// Rule 3, for the spec-wide auth and each protocol's own.
fn auth(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    let auth = &spec.auth;
    if auth.personal_connection
        && (spec.trust != Trust::Builtin
            || auth.kind != AuthKind::Header
            || auth.optional
            || spec.endpoint.base_url_override != BaseUrlOverride::Never)
    {
        errors.push(SpecError::PersonalConnectionNotAllowed);
    }
    static_headers(auth.header.as_deref(), &auth.static_headers, "auth", errors);
    let declared: BTreeSet<SpecProtocol> = spec.protocols.declared().collect();
    for protocol in SpecProtocol::ALL {
        let Some(own) = auth.protocol(protocol) else {
            continue;
        };
        if !declared.contains(&protocol) {
            errors.push(SpecError::AuthWithoutProtocol(protocol));
        }
        if auth.kind != AuthKind::Header {
            errors.push(SpecError::ProtocolAuthNotHeader(protocol));
        }
        let field = format!("auth.{protocol}");
        if has_placeholder(&own.header) {
            errors.push(SpecError::Placeholder(format!("{field}.header")));
        }
        if own
            .format
            .as_deref()
            .is_some_and(|format| has_placeholder(&format.replace("{key}", "")))
        {
            errors.push(SpecError::Placeholder(format!("{field}.format")));
        }
        let merged: BTreeMap<String, String> = auth
            .static_headers
            .iter()
            .chain(&own.static_headers)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let overlap = auth
            .static_headers
            .keys()
            .filter(|name| {
                own.static_headers
                    .keys()
                    .any(|other| other.eq_ignore_ascii_case(name))
            })
            .map(|name| SpecError::DuplicateHeader(name.clone()));
        errors.extend(overlap);
        static_headers(Some(&own.header), &merged, &field, errors);
    }
}

fn static_headers(
    auth_header: Option<&str>,
    headers: &BTreeMap<String, String>,
    field: &str,
    errors: &mut Vec<SpecError>,
) {
    let mut seen: BTreeSet<String> = auth_header.iter().map(|h| h.to_ascii_lowercase()).collect();
    for (name, value) in headers {
        let lower = name.to_ascii_lowercase();
        if FORBIDDEN_STATIC_HEADERS.contains(&lower.as_str()) || lower.starts_with("x-litellm-") {
            errors.push(SpecError::ForbiddenStaticHeader(name.clone()));
        }
        if !seen.insert(lower) {
            errors.push(SpecError::DuplicateHeader(name.clone()));
        }
        if secret_like(value) {
            errors.push(SpecError::SecretLikeValue(format!(
                "{field}.static_headers.{name}"
            )));
        }
    }
}

/// Rule 4.
fn params(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    let declared: BTreeSet<SpecProtocol> = spec.protocols.declared().collect();
    for protocol in SpecProtocol::ALL {
        let table = spec.params.table(protocol);
        if table.is_some() && !declared.contains(&protocol) {
            errors.push(SpecError::ParamsWithoutProtocol(protocol));
        }
        if let Some(table) = table {
            param_table(protocol, table, errors);
            if table.content.is_some() && protocol != SpecProtocol::Chat {
                errors.push(SpecError::ContentUnsupported(protocol));
            }
        }
        if GENERATIVE.contains(&protocol) && declared.contains(&protocol) {
            output_cap(protocol, table, spec.cost_bound.output_cap_enforced, errors);
        }
    }
}

/// The cap field of a generative protocol must be one of its integer cap fields and supported;
/// nothing in the spec may remove it or send a cap above the requested one (E-T11-1 ①, ③).
fn output_cap(
    protocol: SpecProtocol,
    table: Option<&ParamTable>,
    enforced: bool,
    errors: &mut Vec<SpecError>,
) {
    let shape = ParamShape::for_protocol(protocol);
    let named = table.and_then(|t| t.output_cap.as_deref());
    let (cap, valid) = if protocol == SpecProtocol::Messages {
        (Some(MESSAGES_CAP), named.is_none_or(|c| c == MESSAGES_CAP))
    } else {
        let valid = named.is_some_and(|c| {
            shape.cap.contains(&c) && table.is_some_and(|t| t.supported.contains(c))
        });
        (named, valid)
    };
    if !valid && (enforced || named.is_some()) {
        errors.push(SpecError::OutputCapUnsupported { protocol });
    }
    let (Some(table), Some(cap)) = (table, cap) else {
        return;
    };
    let aliases: BTreeSet<&str> = table
        .renames
        .iter()
        .filter(|(_, to)| *to == cap)
        .map(|(from, _)| from.as_str())
        .chain(std::iter::once(cap))
        .collect();
    let guarded = |name: &str| aliases.contains(name) || shape.cap.contains(&name);
    let mut found = BTreeSet::new();
    for (from, to) in &table.renames {
        if (from == cap || shape.cap.contains(&from.as_str())) && to != cap {
            found.insert(SpecError::CapRemoved {
                protocol,
                name: from.clone(),
            });
        }
    }
    for (from, to) in &table.renames {
        if to == cap && !shape.cap.contains(&from.as_str()) {
            found.insert(SpecError::CapRaised {
                protocol,
                name: from.clone(),
                position: "renames",
            });
        }
    }
    let offered = table
        .supported
        .iter()
        .chain(table.renames.keys())
        .chain(table.model_rules.iter().flat_map(|rule| rule.add.iter()));
    for name in offered {
        if shape.cap.contains(&name.as_str()) && !aliases.contains(name.as_str()) {
            found.insert(SpecError::UnrenamedCapAlias {
                protocol,
                name: name.clone(),
            });
        }
    }
    for name in table
        .model_rules
        .iter()
        .flat_map(|rule| rule.remove.iter())
        .chain(table.requires_capability.keys())
    {
        if aliases.contains(name.as_str()) {
            found.insert(SpecError::CapRemoved {
                protocol,
                name: name.clone(),
            });
        }
    }
    for name in table.fixed.keys().filter(|name| guarded(name)) {
        found.insert(SpecError::CapRaised {
            protocol,
            name: name.clone(),
            position: "fixed",
        });
    }
    for (name, _) in table
        .clamps
        .iter()
        .filter(|(name, clamp)| clamp.min.is_some() && guarded(name))
    {
        found.insert(SpecError::CapRaised {
            protocol,
            name: name.clone(),
            position: "clamps",
        });
    }
    errors.extend(found);
}

/// A nested key a spec may declare: two or more plain names joined by dots, the first a field of
/// the request type.
fn nested_key_ok(shape: &ParamShape, path: &str) -> bool {
    let mut segments = path.split('.');
    let plain = |segment: &str| {
        !segment.is_empty()
            && segment
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let first_known = segments
        .next()
        .is_some_and(|first| shape.known.contains(&first));
    let rest: Vec<&str> = segments.collect();
    first_known && !rest.is_empty() && rest.into_iter().all(plain)
}

fn param_table(protocol: SpecProtocol, table: &ParamTable, errors: &mut Vec<SpecError>) {
    let shape = ParamShape::for_protocol(protocol);
    let listed = table
        .supported
        .iter()
        .chain(table.renames.keys())
        .chain(table.clamps.keys())
        .chain(table.fixed.keys())
        .chain(
            table
                .model_rules
                .iter()
                .flat_map(|rule| rule.remove.iter().chain(&rule.add)),
        )
        .filter(|name| !shape.knows(name))
        .map(|name| SpecError::UnknownParam {
            protocol,
            name: name.clone(),
        })
        .collect::<BTreeSet<_>>();
    errors.extend(listed);
    let not_params = table
        .renames
        .keys()
        .chain(table.clamps.keys())
        .chain(table.fixed.keys())
        .filter(|name| shape.knows(name) && !shape.settable(name))
        .map(|name| SpecError::NotAParameter {
            protocol,
            name: name.clone(),
        })
        .collect::<BTreeSet<_>>();
    errors.extend(not_params);
    errors.extend(
        table
            .nested
            .iter()
            .filter(|path| !nested_key_ok(&shape, path))
            .map(|path| SpecError::InvalidNestedKey {
                protocol,
                path: path.clone(),
            }),
    );
    let n_positions = [
        (
            "renames",
            table
                .renames
                .iter()
                .any(|(from, to)| from == "n" || to == "n"),
        ),
        ("clamps", table.clamps.contains_key("n")),
        ("fixed", table.fixed.contains_key("n")),
    ];
    errors.extend(
        n_positions
            .into_iter()
            .filter(|(_, found)| *found)
            .map(|(position, _)| SpecError::NWouldBeDropped { protocol, position }),
    );
    let mut targets = BTreeSet::new();
    for to in table.renames.values() {
        if !targets.insert(to) || table.renames.contains_key(to) {
            errors.push(SpecError::RenameConflict {
                protocol,
                name: to.clone(),
            });
        }
    }
    for (name, clamp) in &table.clamps {
        if !shape.numeric.contains(&name.as_str()) {
            errors.push(SpecError::ClampNotNumeric {
                protocol,
                name: name.clone(),
            });
            continue;
        }
        if shape.is_limit(name) {
            errors.push(SpecError::ClampOnLimit {
                protocol,
                name: name.clone(),
            });
            continue;
        }
        let integral = shape.integral(name);
        let bounds_ok = (clamp.min.is_some() || clamp.max.is_some())
            && clamp.min.zip(clamp.max).is_none_or(|(min, max)| min <= max)
            && [clamp.min, clamp.max]
                .into_iter()
                .flatten()
                .all(|b| b.is_finite() && (!integral || b.fract() == 0.0));
        if !bounds_ok {
            errors.push(SpecError::InvalidClamp {
                protocol,
                name: name.clone(),
            });
        }
    }
    errors.extend(
        table
            .fixed
            .iter()
            .filter(|(name, value)| shape.settable(name) && !(shape.accepts)(name, value))
            .map(|(name, _)| SpecError::InvalidFixedValue {
                protocol,
                name: name.clone(),
            }),
    );
    required_capabilities(protocol, table, errors);
    extra_params(protocol, &shape, table, errors);
    allowed_values(protocol, &shape, table, errors);
}

fn allowed_values(
    protocol: SpecProtocol,
    shape: &ParamShape,
    table: &ParamTable,
    errors: &mut Vec<SpecError>,
) {
    for (key, values) in &table.allowed_values {
        let (name, member) = match key.split_once('.') {
            Some((name, member)) => (name, Some(member)),
            None => (key.as_str(), None),
        };
        let plain_member = member.is_none_or(|member| {
            member
                .strip_prefix(|c: char| c.is_ascii_lowercase())
                .is_some_and(|rest| {
                    rest.chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                })
        });
        if !plain_member {
            errors.push(SpecError::InvalidAllowedValuesKey {
                protocol,
                name: key.clone(),
            });
            continue;
        }
        if !table.supported.contains(name) && !table.extra.contains_key(name) {
            errors.push(SpecError::AllowedValuesNotSupported {
                protocol,
                name: key.clone(),
            });
        }
        if values.is_empty() {
            errors.push(SpecError::AllowedValuesEmpty {
                protocol,
                name: key.clone(),
            });
        }
        if member.is_none()
            && shape.settable(name)
            && values.iter().any(|value| !(shape.accepts)(name, value))
        {
            errors.push(SpecError::InvalidAllowedValue {
                protocol,
                name: key.clone(),
            });
        }
    }
}

/// A parameter that requires a capability is one the client can send: the support table, a
/// rename source, an `extra` name or a name a model rule adds. The capability itself is one of the
/// closed set `CapabilityFlag` parses.
fn required_capabilities(protocol: SpecProtocol, table: &ParamTable, errors: &mut Vec<SpecError>) {
    let offered = |name: &String| {
        table.supported.contains(name)
            || table.renames.contains_key(name)
            || table.extra.contains_key(name)
            || table.model_rules.iter().any(|rule| rule.add.contains(name))
    };
    errors.extend(
        table
            .requires_capability
            .keys()
            .filter(|name| !offered(name))
            .map(|name| SpecError::RequiredCapabilityNotOffered {
                protocol,
                name: name.clone(),
            }),
    );
}

fn extra_params(
    protocol: SpecProtocol,
    shape: &ParamShape,
    table: &ParamTable,
    errors: &mut Vec<SpecError>,
) {
    for (name, declared) in &table.extra {
        let plain = name
            .strip_prefix(|c: char| c.is_ascii_lowercase())
            .is_some_and(|rest| {
                rest.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            });
        if !plain {
            errors.push(SpecError::InvalidExtraParamName {
                protocol,
                name: name.clone(),
            });
        }
        if shape.knows(name) {
            errors.push(SpecError::ExtraParamShadowsField {
                protocol,
                name: name.clone(),
            });
        }
        let bounds = [declared.min, declared.max];
        let bounds_ok =
            bounds.into_iter().flatten().all(|b| {
                b.is_finite() && (declared.kind != ExtraKind::Integer || b.fract() == 0.0)
            }) && declared
                .min
                .zip(declared.max)
                .is_none_or(|(min, max)| min <= max)
                && (declared.numeric() || bounds.iter().all(Option::is_none));
        if !bounds_ok {
            errors.push(SpecError::InvalidExtraParamRange {
                protocol,
                name: name.clone(),
            });
        }
    }
}

/// The meters of `Usage` a hook may set through `usage_extras`.
pub const USAGE_EXTRA_METERS: [&str; 3] = ["input_uncached", "cache_read", "output_reasoning"];

/// Rule 5.
fn usage(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    if UsageMapping::from_str(&spec.usage.mapping).is_err() {
        errors.push(SpecError::UnknownUsageMapping(spec.usage.mapping.clone()));
    }
    errors.extend(
        spec.usage
            .extras
            .iter()
            .filter(|name| !USAGE_EXTRA_METERS.contains(&name.as_str()))
            .map(|name| SpecError::UnknownUsageExtra(name.clone())),
    );
    if spec.usage.source == UsageSourceSpec::Estimated {
        errors.extend(
            spec.protocols
                .declared()
                .filter(|p| {
                    spec.protocols
                        .stream_usage(*p)
                        .is_some_and(|u| u != StreamUsage::None)
                })
                .map(|protocol| SpecError::EstimatedWithStreamUsage { protocol }),
        );
    }
}

/// `ContextWindow` -> `context_window`; anything not in that form is refused.
fn error_class(name: &str) -> Option<UpstreamErrorClass> {
    if !name.starts_with(|c: char| c.is_ascii_uppercase())
        || !name.chars().all(|c| c.is_ascii_alphabetic())
    {
        return None;
    }
    let snake = name
        .chars()
        .enumerate()
        .fold(String::new(), |mut out, (i, c)| {
            if c.is_ascii_uppercase() && i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
            out
        });
    UpstreamErrorClass::from_str(&snake).ok()
}

/// Rule 6.
fn error_rules(spec: &ProviderSpec, errors: &mut Vec<SpecError>) -> Vec<ErrorRule> {
    let mut seen = BTreeSet::new();
    spec.errors
        .rules
        .iter()
        .filter_map(|rule| {
            if !seen.insert((rule.status, rule.body_contains.clone())) {
                errors.push(SpecError::DuplicateErrorRule {
                    status: rule.status,
                    body_contains: rule.body_contains.clone(),
                });
            }
            let class = error_class(&rule.class);
            if class.is_none() {
                errors.push(SpecError::UnknownErrorClass(rule.class.clone()));
            }
            class.map(|class| ErrorRule {
                status: Some(rule.status),
                body_contains: rule.body_contains.clone().unwrap_or_default(),
                class,
            })
        })
        .collect()
}

/// Rule 7: 408 and 499 can follow a request the upstream already ran.
fn settlement(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    let s = &spec.settlement;
    let may_have_run = |status: &u16| matches!(status, 408 | 499);
    for status in &s.proven_zero {
        if may_have_run(status) {
            errors.push(SpecError::ProvenZeroMayHaveRun(*status));
        } else if !(400..=499).contains(status) {
            errors.push(SpecError::ProvenZeroNot4xx(*status));
        }
    }
    errors.extend(
        s.proven_zero_5xx
            .iter()
            .filter(|status| !(500..=599).contains(*status))
            .map(|status| SpecError::ProvenZero5xxNot5xx(*status)),
    );
    if !s.proven_zero_5xx.is_empty() {
        if s.contract_evidence.is_empty() {
            errors.push(SpecError::ProvenZero5xxWithoutEvidence);
        }
        if !matches!(spec.trust, Trust::Builtin | Trust::Attested) {
            errors.push(SpecError::ProvenZero5xxUntrusted);
        }
    }
}

/// Rule 8; `output_cap_enforced = false` is valid but marks the spec unboundable.
fn cost_bound(
    spec: &ProviderSpec,
    tokenizers: &[&'static str],
    errors: &mut Vec<SpecError>,
) -> Option<&'static str> {
    match &spec.cost_bound.input {
        InputSource::CountTokens if spec.endpoint.paths.count_tokens.is_none() => {
            errors.push(SpecError::CountTokensPathMissing);
            None
        }
        InputSource::Tokenizer(name) => {
            let found = tokenizers.iter().copied().find(|t| t == name);
            if found.is_none() {
                errors.push(SpecError::UnknownTokenizer(name.clone()));
            }
            found
        }
        InputSource::CountTokens | InputSource::ContextWindow => None,
    }
}

/// A spec whose hook reads the catalog flags says what a model the catalog does not list can do.
/// `requires_capability` reads only what the catalog states, so it needs no profile.
fn unknown_model_profile(spec: &ProviderSpec, quirks: &QuirkRegistry, errors: &mut Vec<SpecError>) {
    let hook = spec
        .quirks
        .as_deref()
        .and_then(|id| quirks.get(id))
        .is_some_and(|hook| hook.reads_flags());
    if hook && spec.capabilities.unknown_model.is_none() {
        errors.push(SpecError::UnknownModelProfileMissing);
    }
}

/// Rule 9.
fn hooks(spec: &ProviderSpec, quirks: &QuirkRegistry, errors: &mut Vec<SpecError>) {
    match (spec.family, &spec.quirks) {
        (Family::CompatConfig, Some(_)) => errors.push(SpecError::QuirksForbidden),
        (Family::CompatQuirks, None) => errors.push(SpecError::QuirksMissing),
        (Family::CompatConfig, None) => {}
        (Family::CompatQuirks, Some(id)) => match quirks.get(id.as_str()) {
            None => errors.push(SpecError::UnregisteredQuirk(id.clone())),
            Some(hook) => {
                let covered = hook.protocols();
                errors.extend(
                    spec.protocols
                        .declared()
                        .filter(|p| !covered.contains(p.protocol()))
                        .map(|protocol| SpecError::QuirkProtocolsUncovered {
                            quirk: id.clone(),
                            protocol,
                        }),
                );
            }
        },
    }
}

struct CompiledRules {
    endpoints: Vec<(GlobMatcher, ProtocolSet)>,
    params: BTreeMap<SpecProtocol, Vec<GlobMatcher>>,
    overlaps: Vec<RuleOverlap>,
}

fn compile(pattern: &str, errors: &mut Vec<SpecError>) -> Option<GlobMatcher> {
    match Glob::new(pattern) {
        Ok(glob) => Some(glob.compile_matcher()),
        Err(_) => {
            errors.push(SpecError::InvalidGlob(pattern.to_owned()));
            None
        }
    }
}

/// Pairs of rules where one glob matches the other's pattern: a model can match both.
fn overlaps(section: &str, rules: &[(&str, &GlobMatcher)]) -> Vec<RuleOverlap> {
    rules
        .iter()
        .enumerate()
        .flat_map(|(i, earlier)| {
            rules
                .iter()
                .skip(i + 1)
                .map(move |later| (*earlier, *later))
        })
        .filter(|((p1, g1), (p2, g2))| g1.is_match(p2) || g2.is_match(p1))
        .map(|((earlier, _), (later, _))| RuleOverlap {
            section: section.to_owned(),
            earlier: earlier.to_owned(),
            later: later.to_owned(),
        })
        .collect()
}

/// Rule 10: every glob compiles; overlapping rules are reported, not refused.
fn model_rules(spec: &ProviderSpec, errors: &mut Vec<SpecError>) -> Option<CompiledRules> {
    let before = errors.len();
    let endpoints: Vec<(GlobMatcher, ProtocolSet)> = spec
        .protocols
        .model_rules
        .iter()
        .filter_map(|rule| {
            compile(&rule.pattern, errors)
                .map(|glob| (glob, rule.endpoints.iter().map(|p| p.protocol()).collect()))
        })
        .collect();
    let params: BTreeMap<SpecProtocol, Vec<GlobMatcher>> = SpecProtocol::ALL
        .into_iter()
        .filter_map(|p| spec.params.table(p).map(|t| (p, t)))
        .map(|(p, table)| {
            let globs = table
                .model_rules
                .iter()
                .filter_map(|rule| compile(&rule.pattern, errors))
                .collect();
            (p, globs)
        })
        .collect();
    if errors.len() > before {
        return None;
    }
    let endpoint_pairs: Vec<(&str, &GlobMatcher)> = spec
        .protocols
        .model_rules
        .iter()
        .map(|r| r.pattern.as_str())
        .zip(endpoints.iter().map(|(g, _)| g))
        .collect();
    let mut found = overlaps("protocols.model_rules", &endpoint_pairs);
    for (protocol, globs) in &params {
        let patterns = spec
            .params
            .table(*protocol)
            .map_or(&[][..], |t| t.model_rules.as_slice());
        let pairs: Vec<(&str, &GlobMatcher)> = patterns
            .iter()
            .map(|r| r.pattern.as_str())
            .zip(globs)
            .collect();
        found.extend(overlaps(&format!("params.{protocol}.model_rules"), &pairs));
    }
    Some(CompiledRules {
        endpoints,
        params,
        overlaps: found,
    })
}
