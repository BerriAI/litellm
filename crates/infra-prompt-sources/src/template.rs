use std::collections::BTreeMap;
use std::io::{self, Write};

use litellm_ports::platform::{TemplateEngine, TemplateError};
use minijinja::value::{Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind, UndefinedBehavior};

const TEMPLATE_NAME: &str = "prompt";
const FORBIDDEN_OPERATOR: char = '~';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineLimits {
    pub max_instructions: u64,
    pub max_output_bytes: usize,
}

impl Default for EngineLimits {
    fn default() -> Self {
        EngineLimits {
            max_instructions: 100_000,
            max_output_bytes: 256 * 1024,
        }
    }
}

/// minijinja started from `Environment::empty()` with a short list of filters and tests of its
/// own, no loader and no multi-template feature, so `import`, `include` and `extends` do not
/// exist and nothing reads a file or the process environment. A missing variable is an error.
/// Fuel bounds the work of one render and the size of what operators and captured blocks build.
/// What fuel does not bound is turning a container that shares its parts with itself into text
/// (a list that holds the same list twice, built a few dozen times, has billions of items), so
/// no filter here stringifies a container, `tojson` and `join` write into a capped buffer, and a
/// template that contains the `~` operator is refused (it stringifies containers too).
#[derive(Debug, Clone, Copy, Default)]
pub struct MiniJinjaEngine {
    limits: EngineLimits,
}

impl MiniJinjaEngine {
    pub fn new(limits: EngineLimits) -> MiniJinjaEngine {
        MiniJinjaEngine { limits }
    }
}

pub struct CompiledTemplate {
    env: Environment<'static>,
    max_output_bytes: usize,
}

struct Capped {
    bytes: Vec<u8>,
    max: usize,
}

impl Capped {
    fn new(max: usize) -> Capped {
        Capped {
            bytes: Vec::new(),
            max,
        }
    }

    fn push(&mut self, text: &str) -> Result<(), Error> {
        self.write_all(text.as_bytes()).map_err(over_limit)
    }

    fn into_string(self) -> Result<String, Error> {
        String::from_utf8(self.bytes)
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, "not valid text"))
    }
}

impl io::Write for Capped {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.bytes.len().saturating_add(buf.len()) > self.max {
            return Err(io::Error::other("output over the limit"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn over_limit(_: io::Error) -> Error {
    Error::new(ErrorKind::WriteFailure, "output over the limit")
}

fn not_text() -> Error {
    Error::new(ErrorKind::InvalidOperation, "the filter needs a string")
}

fn text_of(value: &Value) -> Result<&str, Error> {
    value.as_str().ok_or_else(not_text)
}

fn capitalize_word(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect(),
        None => String::new(),
    }
}

fn title(value: &Value) -> Result<String, Error> {
    Ok(text_of(value)?
        .split(' ')
        .map(capitalize_word)
        .collect::<Vec<_>>()
        .join(" "))
}

fn length(value: &Value) -> Result<usize, Error> {
    value
        .len()
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "the value has no length"))
}

fn default(value: &Value, fallback: Option<Value>, boolean: Option<bool>) -> Value {
    let replace = value.is_undefined() || (boolean == Some(true) && !value.is_true());
    match (replace, fallback) {
        (true, Some(fallback)) => fallback,
        (true, None) => Value::from(""),
        (false, _) => value.clone(),
    }
}

fn first(value: &Value) -> Result<Value, Error> {
    Ok(value.try_iter()?.next().unwrap_or(Value::UNDEFINED))
}

fn last(value: &Value) -> Result<Value, Error> {
    match length(value)?.checked_sub(1) {
        Some(index) => value.get_item_by_index(index),
        None => Ok(Value::UNDEFINED),
    }
}

fn to_int(value: &Value) -> Result<i64, Error> {
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "not an integer"))
}

fn to_float(value: &Value) -> Result<f64, Error> {
    match value.kind() {
        ValueKind::Number => f64::try_from(value.clone())
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, "not a number")),
        _ => text_of(value)?
            .trim()
            .parse()
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, "not a number")),
    }
}

fn scalar_text(item: &Value, out: &mut Capped) -> Result<(), Error> {
    match item.kind() {
        ValueKind::String => out.push(text_of(item)?),
        ValueKind::Number | ValueKind::Bool => out.push(&item.to_string()),
        _ => Err(Error::new(
            ErrorKind::InvalidOperation,
            "join takes strings, numbers and booleans",
        )),
    }
}

fn join(max: usize, value: &Value, separator: Option<&str>) -> Result<String, Error> {
    let separator = separator.unwrap_or_default();
    let mut out = Capped::new(max);
    for (index, item) in value.try_iter()?.enumerate() {
        if index > 0 {
            out.push(separator)?;
        }
        scalar_text(&item, &mut out)?;
    }
    out.into_string()
}

fn tojson(max: usize, value: &Value) -> Result<String, Error> {
    let mut out = Capped::new(max);
    serde_json::to_writer(&mut out, value).map_err(|failure| {
        if failure.is_io() {
            over_limit(io::Error::other("output over the limit"))
        } else {
            Error::new(ErrorKind::BadSerialization, "not serializable")
        }
    })?;
    out.into_string()
}

fn environment(limits: EngineLimits) -> Environment<'static> {
    let max = limits.max_output_bytes;
    let mut env = Environment::empty();
    env.set_undefined_behavior(UndefinedBehavior::Strict);
    env.set_fuel(Some(limits.max_instructions));
    env.add_function("range", minijinja::functions::range);
    env.add_filter("upper", |value: &Value| {
        text_of(value).map(str::to_uppercase)
    });
    env.add_filter("lower", |value: &Value| {
        text_of(value).map(str::to_lowercase)
    });
    env.add_filter("trim", |value: &Value| {
        text_of(value).map(|text| text.trim().to_owned())
    });
    env.add_filter("capitalize", |value: &Value| {
        text_of(value).map(capitalize_word)
    });
    env.add_filter("title", |value: &Value| title(value));
    env.add_filter("length", |value: &Value| length(value));
    env.add_filter("default", default);
    env.add_filter("d", default);
    env.add_filter("first", |value: &Value| first(value));
    env.add_filter("last", |value: &Value| last(value));
    env.add_filter("int", |value: &Value| to_int(value));
    env.add_filter("float", |value: &Value| to_float(value));
    env.add_filter("join", move |value: &Value, separator: Option<&str>| {
        join(max, value, separator)
    });
    env.add_filter("tojson", move |value: &Value| tojson(max, value));
    env.add_test("defined", |value: &Value| !value.is_undefined());
    env.add_test("undefined", |value: &Value| value.is_undefined());
    env.add_test("none", |value: &Value| value.is_none());
    env.add_test("string", |value: &Value| value.kind() == ValueKind::String);
    env.add_test("number", |value: &Value| value.kind() == ValueKind::Number);
    env.add_test("sequence", |value: &Value| value.kind() == ValueKind::Seq);
    env.add_test("mapping", |value: &Value| value.kind() == ValueKind::Map);
    env
}

fn error(error: &Error) -> TemplateError {
    match error.kind() {
        ErrorKind::SyntaxError | ErrorKind::BadEscape | ErrorKind::InvalidDelimiter => {
            TemplateError::Syntax { line: error.line() }
        }
        ErrorKind::UndefinedError => TemplateError::MissingVariable,
        ErrorKind::OutOfFuel => TemplateError::TooManyInstructions,
        ErrorKind::WriteFailure => TemplateError::OutputTooLong,
        _ => TemplateError::Failed,
    }
}

fn forbidden_operator_line(src: &str) -> Option<usize> {
    src.lines()
        .position(|line| line.contains(FORBIDDEN_OPERATOR))
        .map(|index| index + 1)
}

impl TemplateEngine for MiniJinjaEngine {
    type Compiled = CompiledTemplate;

    fn compile(&self, src: &str) -> Result<CompiledTemplate, TemplateError> {
        if let Some(line) = forbidden_operator_line(src) {
            return Err(TemplateError::Syntax { line: Some(line) });
        }
        let mut env = environment(self.limits);
        env.add_template_owned(TEMPLATE_NAME, src.to_owned())
            .map_err(|failure| error(&failure))?;
        Ok(CompiledTemplate {
            env,
            max_output_bytes: self.limits.max_output_bytes,
        })
    }

    fn render(
        &self,
        template: &CompiledTemplate,
        vars: &serde_json::Value,
    ) -> Result<String, TemplateError> {
        let compiled = template
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|failure| error(&failure))?;
        let mut out = Capped::new(template.max_output_bytes);
        compiled
            .render_captured_to(json_value(vars), &mut out)
            .map_err(|failure| error(&failure))?;
        out.into_string().map_err(|_| TemplateError::Failed)
    }
}

fn json_value(json: &serde_json::Value) -> Value {
    match json {
        serde_json::Value::Null => Value::from(()),
        serde_json::Value::Bool(flag) => Value::from(*flag),
        serde_json::Value::Number(number) => number
            .as_i64()
            .map(Value::from)
            .or_else(|| number.as_u64().map(Value::from))
            .or_else(|| number.as_f64().map(Value::from))
            .unwrap_or(Value::UNDEFINED),
        serde_json::Value::String(text) => Value::from(text.as_str()),
        serde_json::Value::Array(items) => items.iter().map(json_value).collect(),
        serde_json::Value::Object(fields) => fields
            .iter()
            .map(|(key, field)| (key.as_str(), json_value(field)))
            .collect::<BTreeMap<_, _>>()
            .into(),
    }
}
