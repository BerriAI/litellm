//! The load-time check of a provider spec (§7.4.3 rules 1–10), shared by the built-in spec test
//! and runtime loading.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::sync::Arc;

use globset::{Glob, GlobMatcher};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::UsageMapping;
use litellm_infra_providers_core::error::ErrorRule;
use litellm_ports::catalog::StoredSpec;
use litellm_ports::provider::ProtocolSet;
use url::Url;

use crate::BUILTIN_SPECS;
use crate::params::ParamShape;
use crate::quirks::{QuirkRegistry, builtin_registry};
use crate::spec::{
    AuthKind, Family, InputSource, KnownIds, MESSAGES_CAP, ParamTable, ProviderSpec, RuleOverlap,
    SCHEMA_VERSION, SpecError, SpecProtocol, StreamUsage, Trust, UsageSourceSpec, ValidatedSpec,
    spec_hash,
};

/// The built-in local-class specs that may reach a private network (§7.4.2, §8.14).
const LOCAL_SPECS: [&str; 6] = [
    "ollama",
    "lm_studio",
    "llamafile",
    "docker_model_runner",
    "lemonade",
    "hosted_vllm",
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
    let rules = model_rules(&spec, &mut errors);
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
fn url(spec: &ProviderSpec, errors: &mut Vec<SpecError>) -> Option<Url> {
    let endpoint = &spec.endpoint;
    let builtin = spec.trust == Trust::Builtin;
    if endpoint.allow_private_network && !(builtin && LOCAL_SPECS.contains(&spec.id.as_str())) {
        errors.push(SpecError::PrivateNetworkNotAllowed);
    }
    let placeholders =
        std::iter::once(("endpoint.base_url".to_owned(), endpoint.base_url.as_str()))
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
    let Ok(base_url) = Url::parse(&endpoint.base_url) else {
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
    Some(base_url)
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
            if table.content.is_some() {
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
    for name in table.model_rules.iter().flat_map(|rule| rule.remove.iter()) {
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
}

/// Rule 5.
fn usage(spec: &ProviderSpec, errors: &mut Vec<SpecError>) {
    if UsageMapping::from_str(&spec.usage.mapping).is_err() {
        errors.push(SpecError::UnknownUsageMapping(spec.usage.mapping.clone()));
    }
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

/// A built-in spec that fails `validate`, or whose `id` is not the one it is listed under.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("built-in spec `{id}` is invalid: {errors:?}")]
pub struct BuiltinSpecError {
    pub id: &'static str,
    pub errors: Vec<SpecError>,
}

/// Validated specs by id, each with the text it was loaded from.
#[derive(Debug, Clone, Default)]
pub struct SpecSet {
    specs: BTreeMap<String, (Arc<ValidatedSpec>, &'static str)>,
}

impl SpecSet {
    /// Validates `BUILTIN_SPECS` with `builtin_registry()`; every id and alias must be unique.
    pub fn builtin(tokenizers: &[&'static str]) -> Result<SpecSet, BuiltinSpecError> {
        BUILTIN_SPECS
            .iter()
            .try_fold(SpecSet::default(), |mut set, &(id, text)| {
                let invalid = |errors| BuiltinSpecError { id, errors };
                let spec = ProviderSpec::from_toml(text).map_err(|e| invalid(vec![e]))?;
                if spec.id != id {
                    return Err(invalid(vec![SpecError::InvalidId(spec.id)]));
                }
                let known = KnownIds::new(set.names());
                let valid =
                    validate(spec, &known, tokenizers, builtin_registry()).map_err(invalid)?;
                set.specs.insert(id.to_owned(), (Arc::new(valid), text));
                Ok(set)
            })
    }

    fn names(&self) -> Vec<String> {
        self.specs
            .values()
            .flat_map(|(spec, _)| {
                std::iter::once(spec.spec().id.clone()).chain(spec.spec().aliases.iter().cloned())
            })
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<&Arc<ValidatedSpec>> {
        self.specs.get(id).map(|(spec, _)| spec)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Arc<ValidatedSpec>> {
        self.specs.values().map(|(spec, _)| spec)
    }

    /// The `(id, hash, text)` rows a catalog activation pins (D28, P-6).
    pub fn stored(&self) -> Vec<StoredSpec> {
        self.specs
            .iter()
            .map(|(id, (spec, text))| StoredSpec {
                spec_id: id.clone(),
                spec_hash: spec.hash(),
                content: (*text).to_owned(),
            })
            .collect()
    }
}
