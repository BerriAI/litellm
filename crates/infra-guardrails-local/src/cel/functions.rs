//! The native functions of the CEL context (§8.20.8). The set is exactly
//! `ALLOWED_FUNCTIONS` and there is no network function. Regex and schema arguments are
//! literals checked at save time, so only the bounded regex cache is shared between calls.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use cel_interpreter::extractors::{Arguments, This};
use cel_interpreter::{Context, ExecutionError, ResolveResult, Value, to_value};
use litellm_domain::detect::code::{contains_language, fenced_blocks};
use litellm_domain::guardrails::cel_cost::CelLimits;
use regex::{NoExpand, Regex, RegexBuilder};
use serde::{Serialize, Serializer};
use serde_json::Value as Json;

pub(crate) const NAMESPACES: [&str; 5] = ["re", "json", "url", "code", "text"];
pub(crate) const RANGE_GUARD: &str = "@range_guard";

const REGEX_SIZE_LIMIT: usize = 1 << 20;
const REGEX_DFA_SIZE_LIMIT: usize = 2 << 20;
const MAX_CACHED_REGEXES: usize = 256;
const MIN_CODE_CONFIDENCE: f32 = 0.5;
const URL_PATTERN: &str = r"(?i)https?://(?:[-\w.]|(?:%[0-9a-f]{2}))+[^\s]*";
const SCHEMA_KEYWORDS: [&str; 5] = ["type", "required", "properties", "items", "enum"];
const SCHEMA_ANNOTATIONS: [&str; 4] = ["$schema", "$id", "title", "description"];

static URL_REGEX: LazyLock<Result<Regex, regex::Error>> = LazyLock::new(|| Regex::new(URL_PATTERN));

struct JsonView<'a>(&'a Json);

impl Serialize for JsonView<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Json::Null => serializer.serialize_unit(),
            Json::Bool(b) => serializer.serialize_bool(*b),
            Json::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(i), _, _) => serializer.serialize_i64(i),
                (None, Some(u), _) => serializer.serialize_u64(u),
                (None, None, Some(f)) => serializer.serialize_f64(f),
                (None, None, None) => serializer.serialize_unit(),
            },
            Json::String(s) => serializer.serialize_str(s),
            Json::Array(items) => serializer.collect_seq(items.iter().map(JsonView)),
            Json::Object(fields) => {
                serializer.collect_map(fields.iter().map(|(key, item)| (key, JsonView(item))))
            }
        }
    }
}

pub(crate) fn serialize_json<S: Serializer>(
    value: &Json,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    JsonView(value).serialize(serializer)
}

pub(crate) struct Library {
    limits: CelLimits,
    regexes: Mutex<HashMap<String, Arc<Regex>>>,
}

fn fail(function: &str, why: &str) -> ExecutionError {
    ExecutionError::function_error(function, why)
}

fn text(s: String) -> Value {
    Value::String(Arc::new(s))
}

fn strings(items: impl IntoIterator<Item = String>) -> Value {
    Value::List(Arc::new(items.into_iter().map(text).collect()))
}

fn string_items<'a>(function: &str, list: &'a [Value]) -> Result<Vec<&'a str>, ExecutionError> {
    list.iter()
        .map(|item| match item {
            Value::String(s) => Ok(s.as_str()),
            _ => Err(fail(function, "expected a list of strings")),
        })
        .collect()
}

fn count(function: &str, n: usize) -> ResolveResult {
    i64::try_from(n)
        .map(Value::Int)
        .map_err(|_| fail(function, "count out of range"))
}

impl Library {
    pub(crate) fn new(limits: CelLimits) -> Library {
        Library {
            limits,
            regexes: Mutex::new(HashMap::new()),
        }
    }

    fn regex(&self, function: &str, pattern: &str) -> Result<Arc<Regex>, ExecutionError> {
        let mut cache = self.regexes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = cache.get(pattern) {
            return Ok(Arc::clone(found));
        }
        let built = RegexBuilder::new(pattern)
            .size_limit(REGEX_SIZE_LIMIT)
            .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
            .build()
            .map_err(|_| fail(function, "invalid regex"))?;
        let built = Arc::new(built);
        if cache.len() >= MAX_CACHED_REGEXES {
            cache.clear();
        }
        cache.insert(pattern.to_owned(), Arc::clone(&built));
        Ok(built)
    }

    fn within_result(&self, function: &str, len: usize) -> Result<(), ExecutionError> {
        let max = usize::try_from(self.limits.max_result_bytes).unwrap_or(usize::MAX);
        if len > max {
            return Err(fail(function, "result is too large"));
        }
        Ok(())
    }

    fn list_cap(&self) -> usize {
        usize::try_from(self.limits.list_len).unwrap_or(usize::MAX)
    }

    fn parse_json(&self, source: &str) -> ResolveResult {
        let max_bytes = usize::try_from(self.limits.json_arg_bytes).unwrap_or(usize::MAX);
        if source.len() > max_bytes {
            return Err(fail("parse", "json input is too large"));
        }
        let max_depth = usize::try_from(self.limits.json_parse_depth).unwrap_or(usize::MAX);
        if nesting_depth(source.as_bytes()) > max_depth {
            return Err(fail("parse", "json is nested too deeply"));
        }
        match serde_json::from_str::<Json>(source) {
            Ok(parsed) => to_value(JsonView(&parsed))
                .map_err(|_| fail("parse", "json value not representable")),
            Err(_) => Ok(Value::Null),
        }
    }

    fn schema_valid(&self, schema: &str, value: &Value) -> ResolveResult {
        let schema: Json =
            serde_json::from_str(schema).map_err(|_| fail("schema_valid", "schema is not json"))?;
        let max_depth = usize::try_from(self.limits.json_parse_depth).unwrap_or(usize::MAX);
        let instance = to_json("schema_valid", value, max_depth)?;
        schema_accepts(&schema, &instance, max_depth)
            .map(Value::Bool)
            .map_err(|why| fail("schema_valid", why))
    }

    fn stringify(&self, value: &Value) -> ResolveResult {
        let max_depth = usize::try_from(self.limits.json_parse_depth).unwrap_or(usize::MAX);
        let json = to_json("stringify", value, max_depth)?;
        let out = serde_json::to_string(&json)
            .map_err(|_| fail("stringify", "value not representable"))?;
        self.within_result("stringify", out.len())?;
        Ok(text(out))
    }

    fn replace(&self, pattern: &str, subject: &str, replacement: &str) -> ResolveResult {
        let re = self.regex("replace", pattern)?;
        let out = re.replace_all(subject, NoExpand(replacement));
        self.within_result("replace", out.len())?;
        Ok(text(out.into_owned()))
    }

    fn find_all(&self, pattern: &str, subject: &str) -> ResolveResult {
        let re = self.regex("find_all", pattern)?;
        Ok(strings(
            re.find_iter(subject)
                .take(self.list_cap())
                .map(|m| m.as_str().to_owned()),
        ))
    }

    fn urls(&self, subject: &str) -> ResolveResult {
        let Ok(re) = URL_REGEX.as_ref() else {
            return Err(fail("extract", "url pattern unavailable"));
        };
        Ok(strings(
            re.find_iter(subject)
                .take(self.list_cap())
                .map(|m| m.as_str().to_owned()),
        ))
    }
}

fn nesting_depth(bytes: &[u8]) -> usize {
    let (mut depth, mut max, mut in_string, mut escaped) = (0usize, 0usize, false, false);
    for &byte in bytes {
        if in_string {
            match (escaped, byte) {
                (true, _) => escaped = false,
                (false, b'\\') => escaped = true,
                (false, b'"') => in_string = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                max = max.max(depth);
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max
}

fn to_json(function: &str, value: &Value, depth: usize) -> Result<Json, ExecutionError> {
    let Some(below) = depth.checked_sub(1) else {
        return Err(fail(function, "value is nested too deeply"));
    };
    Ok(match value {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Int(i) => Json::from(*i),
        Value::UInt(u) => Json::from(*u),
        Value::Float(f) => serde_json::Number::from_f64(*f).map_or(Json::Null, Json::Number),
        Value::String(s) => Json::String(s.to_string()),
        Value::List(items) => Json::Array(
            items
                .iter()
                .map(|item| to_json(function, item, below))
                .collect::<Result<_, _>>()?,
        ),
        Value::Map(map) => Json::Object(
            map.map
                .iter()
                .map(|(key, item)| Ok((key.to_string(), to_json(function, item, below)?)))
                .collect::<Result<_, ExecutionError>>()?,
        ),
        Value::Bytes(_) | Value::Function(_, _) => {
            return Err(fail(function, "value is not representable as json"));
        }
    })
}

fn json_type_is(name: &str, instance: &Json) -> Result<bool, &'static str> {
    Ok(match name {
        "object" => instance.is_object(),
        "array" => instance.is_array(),
        "string" => instance.is_string(),
        "number" => instance.is_number(),
        "integer" => instance.as_number().is_some_and(|n| {
            n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)
        }),
        "boolean" => instance.is_boolean(),
        "null" => instance.is_null(),
        _ => return Err("unsupported schema type"),
    })
}

fn schema_accepts(schema: &Json, instance: &Json, depth: usize) -> Result<bool, &'static str> {
    let Some(below) = depth.checked_sub(1) else {
        return Err("schema or value is nested too deeply");
    };
    let Json::Object(keywords) = schema else {
        return Err("schema must be an object");
    };
    if keywords.keys().any(|k| {
        !SCHEMA_KEYWORDS.contains(&k.as_str()) && !SCHEMA_ANNOTATIONS.contains(&k.as_str())
    }) {
        return Err("unsupported schema keyword");
    }
    if let Some(declared) = keywords.get("type") {
        let names: Vec<&str> = match declared {
            Json::String(name) => vec![name.as_str()],
            Json::Array(items) => items
                .iter()
                .map(|item| item.as_str().ok_or("schema type must be a string"))
                .collect::<Result<_, _>>()?,
            _ => return Err("schema type must be a string or a list"),
        };
        let mut matched = false;
        for name in names {
            matched |= json_type_is(name, instance)?;
        }
        if !matched {
            return Ok(false);
        }
    }
    if let Some(Json::Array(allowed)) = keywords.get("enum")
        && !allowed.contains(instance)
    {
        return Ok(false);
    }
    if let (Some(Json::Array(required)), Json::Object(fields)) =
        (keywords.get("required"), instance)
    {
        for name in required {
            let name = name.as_str().ok_or("required entries must be strings")?;
            if !fields.contains_key(name) {
                return Ok(false);
            }
        }
    }
    if let (Some(Json::Object(properties)), Json::Object(fields)) =
        (keywords.get("properties"), instance)
    {
        for (name, sub) in properties {
            if let Some(field) = fields.get(name)
                && !schema_accepts(sub, field, below)?
            {
                return Ok(false);
            }
        }
    }
    if let (Some(items), Json::Array(elements)) = (keywords.get("items"), instance) {
        for element in elements {
            if !schema_accepts(items, element, below)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn detected_languages(subject: &str, with_mixed: bool) -> Vec<String> {
    let mut found: Vec<String> = fenced_blocks(subject)
        .into_iter()
        .flat_map(|block| {
            let declared = block
                .lang
                .into_iter()
                .filter(|_| block.confidence >= MIN_CODE_CONFIDENCE);
            let mixed = block
                .detected
                .into_iter()
                .filter(|(_, confidence)| with_mixed && *confidence >= MIN_CODE_CONFIDENCE)
                .map(|(lang, _)| lang);
            declared.chain(mixed).collect::<Vec<_>>()
        })
        .collect();
    found.sort();
    found.dedup();
    found
}

pub(crate) fn register(ctx: &mut Context<'_>, lib: &Arc<Library>) {
    for namespace in NAMESPACES {
        ctx.add_variable_from_value(namespace, Value::Null);
    }
    ctx.add_function(RANGE_GUARD, |range: Value| -> ResolveResult {
        match range {
            Value::List(_) | Value::Map(_) => Ok(range),
            _ => Err(fail("range", "comprehension range is not a list or a map")),
        }
    });
    register_matching(ctx, lib);
    register_json(ctx, lib);
    register_url_and_code(ctx, lib);
    register_text(ctx);
}

fn register_matching(ctx: &mut Context<'_>, lib: &Arc<Library>) {
    let l = Arc::clone(lib);
    ctx.add_function(
        "match",
        move |pattern: Arc<String>, subject: Arc<String>| -> ResolveResult {
            Ok(Value::Bool(l.regex("match", &pattern)?.is_match(&subject)))
        },
    );
    let l = Arc::clone(lib);
    ctx.add_function(
        "matches",
        move |This(subject): This<Arc<String>>, pattern: Arc<String>| -> ResolveResult {
            Ok(Value::Bool(
                l.regex("matches", &pattern)?.is_match(&subject),
            ))
        },
    );
    let l = Arc::clone(lib);
    ctx.add_function(
        "find_all",
        move |pattern: Arc<String>, subject: Arc<String>| -> ResolveResult {
            l.find_all(&pattern, &subject)
        },
    );
    let l = Arc::clone(lib);
    ctx.add_function(
        "replace",
        move |pattern: Arc<String>,
              subject: Arc<String>,
              replacement: Arc<String>|
              -> ResolveResult { l.replace(&pattern, &subject, &replacement) },
    );
}

fn register_json(ctx: &mut Context<'_>, lib: &Arc<Library>) {
    let l = Arc::clone(lib);
    ctx.add_function("parse", move |source: Arc<String>| -> ResolveResult {
        l.parse_json(&source)
    });
    let l = Arc::clone(lib);
    ctx.add_function("stringify", move |value: Value| -> ResolveResult {
        l.stringify(&value)
    });
    let l = Arc::clone(lib);
    ctx.add_function(
        "schema_valid",
        move |schema: Arc<String>, value: Value| -> ResolveResult {
            l.schema_valid(&schema, &value)
        },
    );
}

fn register_url_and_code(ctx: &mut Context<'_>, lib: &Arc<Library>) {
    let l = Arc::clone(lib);
    ctx.add_function("extract", move |subject: Arc<String>| -> ResolveResult {
        l.urls(&subject)
    });
    ctx.add_function("is_valid", |candidate: Arc<String>| -> ResolveResult {
        Ok(Value::Bool(
            url::Url::parse(&candidate).is_ok_and(|parsed| parsed.has_host()),
        ))
    });
    ctx.add_function("domain", |candidate: Arc<String>| -> ResolveResult {
        Ok(text(
            url::Url::parse(&candidate)
                .ok()
                .and_then(|parsed| parsed.host_str().map(str::to_owned))
                .unwrap_or_default(),
        ))
    });
    ctx.add_function("detect", |subject: Arc<String>| -> ResolveResult {
        Ok(strings(detected_languages(&subject, false)))
    });
    ctx.add_function("languages", |subject: Arc<String>| -> ResolveResult {
        Ok(strings(detected_languages(&subject, true)))
    });
    ctx.add_function(
        "contains_language",
        |Arguments(args): Arguments| -> ResolveResult {
            let (subject, wanted, confidence) = match args.as_slice() {
                [Value::String(subject), Value::List(wanted)] => {
                    (subject, wanted, MIN_CODE_CONFIDENCE)
                }
                [
                    Value::String(subject),
                    Value::List(wanted),
                    Value::Float(min),
                ] => {
                    let min = *min as f32;
                    (subject, wanted, min)
                }
                _ => {
                    return Err(fail(
                        "contains_language",
                        "expected (string, list<string>[, double])",
                    ));
                }
            };
            let wanted = string_items("contains_language", wanted)?;
            Ok(Value::Bool(contains_language(subject, &wanted, confidence)))
        },
    );
}

fn register_text(ctx: &mut Context<'_>) {
    ctx.add_function(
        "contains_any",
        |subject: Arc<String>, words: Arc<Vec<Value>>| -> ResolveResult {
            let words = string_items("contains_any", &words)?;
            Ok(Value::Bool(words.iter().any(|w| subject.contains(w))))
        },
    );
    ctx.add_function(
        "contains_all",
        |subject: Arc<String>, words: Arc<Vec<Value>>| -> ResolveResult {
            let words = string_items("contains_all", &words)?;
            Ok(Value::Bool(words.iter().all(|w| subject.contains(w))))
        },
    );
    ctx.add_function("word_count", |subject: Arc<String>| -> ResolveResult {
        count("word_count", subject.split_whitespace().count())
    });
    ctx.add_function("char_count", |subject: Arc<String>| -> ResolveResult {
        count("char_count", subject.chars().count())
    });
    ctx.add_function("lower", |subject: Arc<String>| -> ResolveResult {
        Ok(text(subject.to_lowercase()))
    });
    ctx.add_function("upper", |subject: Arc<String>| -> ResolveResult {
        Ok(text(subject.to_uppercase()))
    });
    ctx.add_function("trim", |subject: Arc<String>| -> ResolveResult {
        Ok(text(subject.trim().to_owned()))
    });
}
