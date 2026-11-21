use std::collections::BTreeMap;
use std::io::{self, Write};

use litellm_ports::platform::{TemplateEngine, TemplateError};
use minijinja::machinery::ast::{BinOpKind, CallArg, CompareOpKind, Expr, Stmt};
use minijinja::value::{Value, ValueKind};
use minijinja::{Environment, Error, ErrorKind, UndefinedBehavior};

const TEMPLATE_NAME: &str = "prompt";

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

type Verdict = Result<(), u16>;

const RANGE: &str = "range";

fn all<T>(items: &[T], check: impl Fn(&T) -> Verdict) -> Verdict {
    items.iter().try_for_each(check)
}

fn maybe(expr: &Option<Expr<'_>>) -> Verdict {
    expr.as_ref().map_or(Ok(()), check_expr)
}

fn args(args: &[CallArg<'_>]) -> Verdict {
    all(args, |arg| match arg {
        CallArg::Pos(expr)
        | CallArg::Kwarg(_, expr)
        | CallArg::PosSplat(expr)
        | CallArg::KwargSplat(expr) => check_expr(expr),
    })
}

fn is_literal(expr: &Expr<'_>) -> bool {
    expr.as_const().is_some()
}

fn is_literal_collection(expr: &Expr<'_>) -> bool {
    expr.as_const()
        .is_some_and(|value| matches!(value.kind(), ValueKind::Seq | ValueKind::Map))
}

fn comparable(left: &Expr<'_>, right: &Expr<'_>) -> Verdict {
    if is_literal(left) || is_literal(right) {
        return Ok(());
    }
    Err(left.span().start_line)
}

fn member_of(needle: &Expr<'_>, haystack: &Expr<'_>) -> Verdict {
    if is_literal(needle) || is_literal_collection(haystack) {
        return Ok(());
    }
    Err(needle.span().start_line)
}

fn check_stmt(stmt: &Stmt<'_>) -> Verdict {
    match stmt {
        Stmt::Template(node) => all(&node.children, check_stmt),
        Stmt::EmitExpr(node) => check_expr(&node.expr),
        Stmt::EmitRaw(_) => Ok(()),
        Stmt::ForLoop(node) => {
            check_expr(&node.target)?;
            check_expr(&node.iter)?;
            maybe(&node.filter_expr)?;
            all(&node.body, check_stmt)?;
            all(&node.else_body, check_stmt)
        }
        Stmt::IfCond(node) => {
            check_expr(&node.expr)?;
            all(&node.true_body, check_stmt)?;
            all(&node.false_body, check_stmt)
        }
        Stmt::WithBlock(node) => {
            all(&node.assignments, |(target, value)| {
                check_expr(target)?;
                check_expr(value)
            })?;
            all(&node.body, check_stmt)
        }
        Stmt::Set(node) => {
            check_expr(&node.target)?;
            check_expr(&node.expr)
        }
        _ => Err(0),
    }
}

fn check_call(node: &minijinja::machinery::ast::Call<'_>) -> Verdict {
    match &node.expr {
        Expr::Var(callee) if callee.id == RANGE => args(&node.args),
        other => Err(other.span().start_line),
    }
}

fn check_binop(expr: &Expr<'_>, node: &minijinja::machinery::ast::BinOp<'_>) -> Verdict {
    match node.op {
        BinOpKind::Concat => return Err(expr.span().start_line),
        BinOpKind::In => member_of(&node.left, &node.right)?,
        BinOpKind::Eq
        | BinOpKind::Ne
        | BinOpKind::Lt
        | BinOpKind::Lte
        | BinOpKind::Gt
        | BinOpKind::Gte => comparable(&node.left, &node.right)?,
        BinOpKind::ScAnd
        | BinOpKind::ScOr
        | BinOpKind::Add
        | BinOpKind::Sub
        | BinOpKind::Mul
        | BinOpKind::Div
        | BinOpKind::FloorDiv
        | BinOpKind::Rem
        | BinOpKind::Pow => {}
    }
    check_expr(&node.left)?;
    check_expr(&node.right)
}

fn check_compare(node: &minijinja::machinery::ast::Compare<'_>) -> Verdict {
    let mut left = &node.expr;
    check_expr(left)?;
    for op in &node.ops {
        match op.op {
            CompareOpKind::In | CompareOpKind::NotIn => member_of(left, &op.expr)?,
            CompareOpKind::Eq
            | CompareOpKind::Ne
            | CompareOpKind::Lt
            | CompareOpKind::Lte
            | CompareOpKind::Gt
            | CompareOpKind::Gte => comparable(left, &op.expr)?,
        }
        check_expr(&op.expr)?;
        left = &op.expr;
    }
    Ok(())
}

fn check_expr(expr: &Expr<'_>) -> Verdict {
    match expr {
        Expr::Var(_) | Expr::Const(_) => Ok(()),
        Expr::Slice(node) => {
            check_expr(&node.expr)?;
            maybe(&node.start)?;
            maybe(&node.stop)?;
            maybe(&node.step)
        }
        Expr::UnaryOp(node) => check_expr(&node.expr),
        Expr::BinOp(node) => check_binop(expr, node),
        Expr::Compare(node) => check_compare(node),
        Expr::IfExpr(node) => {
            check_expr(&node.test_expr)?;
            check_expr(&node.true_expr)?;
            maybe(&node.false_expr)
        }
        Expr::Filter(node) => {
            maybe(&node.expr)?;
            args(&node.args)
        }
        Expr::Test(node) => {
            check_expr(&node.expr)?;
            args(&node.args)
        }
        Expr::GetAttr(node) => check_expr(&node.expr),
        Expr::GetItem(node) => {
            check_expr(&node.expr)?;
            check_expr(&node.subscript_expr)
        }
        Expr::Call(node) => check_call(node),
        Expr::List(node) => all(&node.items, check_expr),
        Expr::Tuple(node) => all(&node.items, check_expr),
        Expr::Map(node) => {
            if let Some(key) = node.keys.iter().find(|key| !is_literal(key)) {
                return Err(key.span().start_line);
            }
            all(&node.values, check_expr)
        }
    }
}

/// Admits only the node shapes a prompt template needs and refuses everything else, so a node
/// minijinja adds later is refused until someone allows it. Statements: text, output, `for`,
/// `if`, `with` and `set`, but no captured output (`{% set %}` blocks, filter blocks, macros and
/// `{% call %}` build the text of a container that shares its parts with itself in full before
/// fuel is charged). Expressions: no `~` (it turns containers into text), no call but `range`
/// (`loop.changed(a)` and `loop.cycle` compare values), map keys only literals (a map orders its
/// keys by comparing them), and a comparison only when an operand is a literal, `in` only when the
/// needle is a literal or the haystack is a literal list or map (a string haystack turns a
/// needle into text). Equality, ordering and hashing recurse through a container that shares its
/// parts with itself, so one comparison of two such values can take hours.
fn guard(env: &Environment<'_>, src: &str) -> Result<(), TemplateError> {
    let ast = minijinja::machinery::parse(src, TEMPLATE_NAME, env.syntax().clone())
        .map_err(|failure| error(&failure))?;
    check_stmt(&ast).map_err(|line| TemplateError::Syntax {
        line: (line > 0).then(|| usize::from(line)),
    })
}

impl TemplateEngine for MiniJinjaEngine {
    type Compiled = CompiledTemplate;

    fn compile(&self, src: &str) -> Result<CompiledTemplate, TemplateError> {
        let mut env = environment(self.limits);
        guard(&env, src)?;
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
