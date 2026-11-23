//! Static admission check for CEL guardrail programs (§8.20.8). The parser only produces
//! the AST; nothing here evaluates a program. A program is accepted when its source, node
//! count, depth and comprehension nesting are within bounds, it only calls the allowed
//! functions with literal regex and schema arguments, and its worst-case cost, computed
//! from the documented input bounds, stays under `max_cost`.

use cel_parser::Parser;
use cel_parser::ast::{CallExpr, ComprehensionExpr, EntryExpr, Expr, IdedExpr, operators};
use cel_parser::reference::Val;
use regex::RegexBuilder;

const REGEX_SIZE_LIMIT: usize = 1 << 20;
const REGEX_DFA_SIZE_LIMIT: usize = 2 << 20;
const PARSE_STACK_BYTES: usize = 64 * 1024 * 1024;
const JSON_ESCAPE_FACTOR: u64 = 6;
const UPPERCASE_EXPANSION: u64 = 3;
const CODE_SCAN_FACTOR: u64 = 8;
const CODE_LANGUAGES: u64 = 16;
const LANGUAGE_NAME_BYTES: u64 = 32;
const MIN_URL_BYTES: u64 = 5;
const NAME_BYTES: u64 = 256;
const ROLE_BYTES: u64 = 32;
const DIRECTION_BYTES: u64 = 16;

pub const ALLOWED_FUNCTIONS: [&str; 19] = [
    "re.match",
    "re.find_all",
    "re.replace",
    "json.parse",
    "json.stringify",
    "json.schema_valid",
    "url.extract",
    "url.is_valid",
    "url.domain",
    "code.detect",
    "code.languages",
    "code.contains_language",
    "text.contains_any",
    "text.contains_all",
    "text.word_count",
    "text.char_count",
    "text.lower",
    "text.upper",
    "text.trim",
];

/// The CEL standard functions a program may use besides [`ALLOWED_FUNCTIONS`].
pub const STANDARD_BUILTINS: [&str; 9] = [
    "size",
    "contains",
    "startsWith",
    "endsWith",
    "matches",
    "int",
    "uint",
    "double",
    "string",
];

const NAMESPACES: [&str; 5] = ["re", "json", "url", "code", "text"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CelLimits {
    pub max_source_bytes: usize,
    pub max_nodes: usize,
    pub max_depth: usize,
    pub max_comprehension_nesting: usize,
    pub max_cost: u64,
    pub texts_total_bytes: u64,
    pub list_len: u64,
    pub json_arg_bytes: u64,
    pub json_parse_depth: u32,
    pub max_result_bytes: u64,
}

impl Default for CelLimits {
    fn default() -> CelLimits {
        CelLimits {
            max_source_bytes: 16 * 1024,
            max_nodes: 2_000,
            max_depth: 32,
            max_comprehension_nesting: 2,
            max_cost: 10_000_000,
            texts_total_bytes: 256 * 1024,
            list_len: 1_000,
            json_arg_bytes: 64 * 1024,
            json_parse_depth: 64,
            max_result_bytes: 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CelProgramInfo {
    pub cost: u64,
    pub nodes: usize,
    pub depth: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CelRejection {
    #[error("program source is too large")]
    TooLarge,
    #[error("program has too many nodes")]
    TooManyNodes,
    #[error("program is nested too deeply")]
    TooDeep,
    #[error("comprehensions are nested too deeply")]
    NestedComprehension,
    #[error("a comprehension may only range over an input list or its direct fields")]
    ComprehensionOverDerivedList,
    #[error("regex arguments must be string literals")]
    DynamicRegex,
    #[error("json schema arguments must be string literals")]
    DynamicSchema,
    #[error("json schema uses a keyword that is not supported")]
    UnsupportedSchemaKeyword,
    #[error("estimated cost {cost} exceeds the maximum {max}")]
    CostExceeded { cost: u64, max: u64 },
    #[error("program does not parse or uses a function that is not allowed")]
    Parse,
}

/// The JSON schema keywords `json.schema_valid` evaluates.
pub const SCHEMA_KEYWORDS: [&str; 5] = ["type", "required", "properties", "items", "enum"];
/// The keywords it accepts and ignores.
pub const SCHEMA_ANNOTATIONS: [&str; 4] = ["$schema", "$id", "title", "description"];

/// Whether every keyword of `schema`, and of the schemas under `properties` and `items`, is one
/// `json.schema_valid` evaluates or ignores.
fn schema_supported(schema: &serde_json::Value) -> bool {
    let serde_json::Value::Object(keywords) = schema else {
        return true;
    };
    keywords
        .iter()
        .all(|(keyword, value)| match (keyword.as_str(), value) {
            ("properties", serde_json::Value::Object(fields)) => {
                fields.values().all(schema_supported)
            }
            ("items", items) => schema_supported(items),
            (keyword, _) => {
                SCHEMA_KEYWORDS.contains(&keyword) || SCHEMA_ANNOTATIONS.contains(&keyword)
            }
        })
}

pub fn check_program(src: &str, limits: &CelLimits) -> Result<CelProgramInfo, CelRejection> {
    if src.len() > limits.max_source_bytes {
        return Err(CelRejection::TooLarge);
    }
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .stack_size(PARSE_STACK_BYTES)
            .spawn_scoped(scope, || analyse(src, limits))
            .map_err(|_| CelRejection::Parse)?;
        handle.join().unwrap_or(Err(CelRejection::Parse))
    })
}

fn analyse(src: &str, limits: &CelLimits) -> Result<CelProgramInfo, CelRejection> {
    let ast = Parser::new().parse(src).map_err(|_| CelRejection::Parse)?;
    let mut measured = Measure { nodes: 0, depth: 0 };
    measure(&ast, 1, limits, &mut measured)?;
    let estimator = Estimator { limits };
    let (cost, _) = estimator.eval(&ast, &base_env(limits), 0)?;
    if cost > limits.max_cost {
        return Err(CelRejection::CostExceeded {
            cost,
            max: limits.max_cost,
        });
    }
    Ok(CelProgramInfo {
        cost,
        nodes: measured.nodes,
        depth: measured.depth,
    })
}

struct Measure {
    nodes: usize,
    depth: usize,
}

fn measure(
    e: &IdedExpr,
    depth: usize,
    limits: &CelLimits,
    m: &mut Measure,
) -> Result<(), CelRejection> {
    m.nodes += 1;
    m.depth = m.depth.max(depth);
    if m.nodes > limits.max_nodes {
        return Err(CelRejection::TooManyNodes);
    }
    if depth > limits.max_depth {
        return Err(CelRejection::TooDeep);
    }
    children(&e.expr)
        .into_iter()
        .try_for_each(|child| measure(child, depth + 1, limits, m))
}

pub(crate) fn children(e: &Expr) -> Vec<&IdedExpr> {
    match e {
        Expr::Unspecified | Expr::Ident(_) | Expr::Literal(_) => Vec::new(),
        Expr::Call(c) => c
            .target
            .as_deref()
            .into_iter()
            .chain(c.args.iter())
            .collect(),
        Expr::Comprehension(c) => vec![
            &*c.iter_range,
            &*c.accu_init,
            &*c.loop_cond,
            &*c.loop_step,
            &*c.result,
        ],
        Expr::List(l) => l.elements.iter().collect(),
        Expr::Map(m) => m
            .entries
            .iter()
            .flat_map(|e| entry_exprs(&e.expr))
            .collect(),
        Expr::Struct(s) => s
            .entries
            .iter()
            .flat_map(|e| entry_exprs(&e.expr))
            .collect(),
        Expr::Select(s) => vec![&*s.operand],
    }
}

fn entry_exprs(entry: &EntryExpr) -> Vec<&IdedExpr> {
    match entry {
        EntryExpr::StructField(f) => vec![&f.value],
        EntryExpr::MapEntry(m) => vec![&m.key, &m.value],
    }
}

/// An upper bound on the size of a value, in bytes for strings and in elements for lists.
#[derive(Debug, Clone)]
enum Shape {
    Scalar,
    Str(u64),
    List {
        count: u64,
        elem: Box<Shape>,
        total: Option<u64>,
    },
    Fields(Vec<(&'static str, Shape)>),
    Dyn(u64),
}

impl Shape {
    fn weight(&self) -> u64 {
        match self {
            Shape::Scalar => 1,
            Shape::Str(len) | Shape::Dyn(len) => *len,
            Shape::List { count, elem, total } => total
                .unwrap_or_else(|| count.saturating_mul(elem.weight()))
                .max(*count),
            Shape::Fields(fields) => fields
                .iter()
                .fold(0, |acc, (_, s)| acc.saturating_add(s.weight())),
        }
    }

    fn zero(&self) -> Shape {
        match self {
            Shape::Scalar => Shape::Scalar,
            Shape::Str(_) => Shape::Str(0),
            Shape::Dyn(_) => Shape::Dyn(0),
            Shape::List { count, elem, total } => Shape::List {
                count: *count,
                elem: Box::new(elem.zero()),
                total: total.map(|_| 0),
            },
            Shape::Fields(fields) => {
                Shape::Fields(fields.iter().map(|(n, s)| (*n, s.zero())).collect())
            }
        }
    }

    fn capped(&self, cap: u64) -> Shape {
        match self {
            Shape::Scalar => Shape::Scalar,
            Shape::Str(len) => Shape::Str((*len).min(cap)),
            Shape::Dyn(len) => Shape::Dyn((*len).min(cap)),
            Shape::List { count, elem, total } => Shape::List {
                count: *count,
                elem: Box::new(elem.capped(cap)),
                total: total.map(|t| t.min(cap)),
            },
            Shape::Fields(fields) => {
                Shape::Fields(fields.iter().map(|(n, s)| (*n, s.capped(cap))).collect())
            }
        }
    }
}

fn join(a: &Shape, b: &Shape) -> Shape {
    match (a, b) {
        (Shape::Scalar, Shape::Scalar) => Shape::Scalar,
        (Shape::Str(x), Shape::Str(y)) => Shape::Str(*x.max(y)),
        (
            Shape::List {
                count: c1,
                elem: e1,
                total: t1,
            },
            Shape::List {
                count: c2,
                elem: e2,
                total: t2,
            },
        ) => Shape::List {
            count: *c1.max(c2),
            elem: Box::new(join(e1, e2)),
            total: t1.zip(*t2).map(|(x, y)| x.max(y)),
        },
        _ => Shape::Dyn(a.weight().max(b.weight())),
    }
}

fn concat(a: &Shape, b: &Shape) -> (u64, Shape) {
    match (a, b) {
        (Shape::Scalar, Shape::Scalar) => (1, Shape::Scalar),
        (Shape::Str(x), Shape::Str(y)) => {
            let len = x.saturating_add(*y);
            (len.saturating_add(1), Shape::Str(len))
        }
        (
            Shape::List {
                count: c1,
                elem: e1,
                total: t1,
            },
            Shape::List {
                count: c2,
                elem: e2,
                total: t2,
            },
        ) => {
            let count = c1.saturating_add(*c2);
            (
                count.saturating_add(1),
                Shape::List {
                    count,
                    elem: Box::new(join(e1, e2)),
                    total: t1.zip(*t2).map(|(x, y)| x.saturating_add(y)),
                },
            )
        }
        _ => {
            let len = a.weight().saturating_add(b.weight());
            (len.saturating_add(1), Shape::Dyn(len))
        }
    }
}

type Env = Vec<(String, Shape)>;

fn base_env(limits: &CelLimits) -> Env {
    let list_len = limits.list_len;
    let texts = limits.texts_total_bytes;
    let json = limits.json_arg_bytes;
    let name = || Shape::Str(NAME_BYTES);
    let list_of = |elem: Shape, total: Option<u64>| Shape::List {
        count: list_len,
        elem: Box::new(elem),
        total,
    };
    let input = Shape::Fields(vec![
        ("texts", list_of(Shape::Str(texts), Some(texts))),
        (
            "tool_calls",
            list_of(
                Shape::Fields(vec![("name", name()), ("arguments", Shape::Dyn(json))]),
                None,
            ),
        ),
        (
            "structured_messages",
            list_of(
                Shape::Fields(vec![
                    ("role", Shape::Str(ROLE_BYTES)),
                    ("content", Shape::Str(texts)),
                ]),
                Some(texts),
            ),
        ),
        (
            "images",
            list_of(
                Shape::Fields(vec![("media_type", name()), ("size_bytes", Shape::Scalar)]),
                None,
            ),
        ),
        (
            "mcp",
            Shape::Fields(vec![
                ("server", name()),
                ("tool", name()),
                ("arguments", Shape::Dyn(json)),
                ("result", Shape::Dyn(json)),
            ]),
        ),
    ]);
    let request = Shape::Fields(vec![
        ("model", name()),
        ("user_id", name()),
        ("team_id", name()),
        ("end_user_id", name()),
        ("tags", list_of(name(), Some(json))),
        ("metadata", Shape::Dyn(json)),
    ]);
    vec![
        ("input".to_owned(), input),
        ("direction".to_owned(), Shape::Str(DIRECTION_BYTES)),
        ("request".to_owned(), request),
    ]
}

fn literal_str(e: &IdedExpr) -> Option<&str> {
    match &e.expr {
        Expr::Literal(Val::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn is_input_path(e: &IdedExpr) -> bool {
    match &e.expr {
        Expr::Ident(_) => true,
        Expr::Select(s) => is_input_path(&s.operand),
        Expr::List(l) => l
            .elements
            .iter()
            .all(|el| matches!(el.expr, Expr::Literal(_))),
        _ => false,
    }
}

fn is_operator(name: &str) -> bool {
    name.starts_with(['_', '@']) || name == operators::LOGICAL_NOT || name == operators::NEGATE
}

fn to_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

fn regex_states(pattern: &IdedExpr) -> Result<u64, CelRejection> {
    let src = literal_str(pattern).ok_or(CelRejection::DynamicRegex)?;
    RegexBuilder::new(src)
        .size_limit(REGEX_SIZE_LIMIT)
        .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
        .build()
        .map_err(|_| CelRejection::Parse)?;
    Ok(to_u64(src.len()).max(1))
}

struct Estimator<'a> {
    limits: &'a CelLimits,
}

impl Estimator<'_> {
    fn eval(&self, e: &IdedExpr, env: &Env, level: usize) -> Result<(u64, Shape), CelRejection> {
        match &e.expr {
            Expr::Unspecified | Expr::Struct(_) => Err(CelRejection::Parse),
            Expr::Literal(v) => Ok((1, literal_shape(v))),
            Expr::Ident(name) => env
                .iter()
                .rev()
                .find(|(n, _)| n == name)
                .map(|(_, s)| (1, s.clone()))
                .ok_or(CelRejection::Parse),
            Expr::List(l) => self.list(&l.elements, env, level),
            Expr::Map(m) => self.map(
                m.entries.iter().flat_map(|e| entry_exprs(&e.expr)),
                env,
                level,
            ),
            Expr::Select(s) => {
                let (cost, operand) = self.eval(&s.operand, env, level)?;
                let shape = if s.test {
                    Shape::Scalar
                } else {
                    field_of(&operand, &s.field)?
                };
                Ok((cost.saturating_add(1), shape))
            }
            Expr::Call(c) if is_operator(&c.func_name) => self.operator(c, env, level),
            Expr::Call(c) => self.function(c, env, level),
            Expr::Comprehension(c) => self.comprehension(c, env, level),
        }
    }

    fn eval_all<'e>(
        &self,
        exprs: impl IntoIterator<Item = &'e IdedExpr>,
        env: &Env,
        level: usize,
    ) -> Result<(u64, Vec<Shape>), CelRejection> {
        let mut cost = 0u64;
        let mut shapes = Vec::new();
        for e in exprs {
            let (c, s) = self.eval(e, env, level)?;
            cost = cost.saturating_add(c);
            shapes.push(s);
        }
        Ok((cost, shapes))
    }

    fn list(
        &self,
        elements: &[IdedExpr],
        env: &Env,
        level: usize,
    ) -> Result<(u64, Shape), CelRejection> {
        let (cost, shapes) = self.eval_all(elements, env, level)?;
        let elem = shapes
            .iter()
            .fold(None, |acc: Option<Shape>, s| match acc {
                Some(a) => Some(join(&a, s)),
                None => Some(s.clone()),
            })
            .unwrap_or(Shape::Scalar);
        let total = shapes
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.weight()));
        Ok((
            cost.saturating_add(1),
            Shape::List {
                count: to_u64(shapes.len()),
                elem: Box::new(elem),
                total: Some(total),
            },
        ))
    }

    fn map<'e>(
        &self,
        parts: impl IntoIterator<Item = &'e IdedExpr>,
        env: &Env,
        level: usize,
    ) -> Result<(u64, Shape), CelRejection> {
        let (cost, shapes) = self.eval_all(parts, env, level)?;
        let bytes = shapes
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.weight()));
        Ok((cost.saturating_add(1), Shape::Dyn(bytes)))
    }

    fn operator(
        &self,
        c: &CallExpr,
        env: &Env,
        level: usize,
    ) -> Result<(u64, Shape), CelRejection> {
        let (cost, shapes) = self.eval_all(&c.args, env, level)?;
        let step = |extra: u64, shape: Shape| Ok((cost.saturating_add(extra), shape));
        match (c.func_name.as_str(), shapes.as_slice()) {
            (operators::ADD, [a, b]) => {
                let (extra, shape) = concat(a, b);
                step(extra, shape)
            }
            (operators::CONDITIONAL, [_, a, b]) => step(1, join(a, b)),
            (operators::LOGICAL_AND | operators::LOGICAL_OR, [_, _])
            | (operators::SUBSTRACT | operators::MULTIPLY | operators::DIVIDE, [_, _])
            | (operators::MODULO, [_, _])
            | (operators::LOGICAL_NOT | operators::NEGATE | operators::NOT_STRICTLY_FALSE, [_]) => {
                step(1, Shape::Scalar)
            }
            (
                operators::EQUALS
                | operators::NOT_EQUALS
                | operators::GREATER
                | operators::GREATER_EQUALS
                | operators::LESS
                | operators::LESS_EQUALS,
                [a, b],
            ) => step(a.weight().max(b.weight()).saturating_add(1), Shape::Scalar),
            (operators::INDEX, [container, _]) => step(1, element_of(container)?),
            (operators::IN, [_, container]) => {
                step(container.weight().saturating_add(1), Shape::Scalar)
            }
            _ => Err(CelRejection::Parse),
        }
    }

    fn function(
        &self,
        c: &CallExpr,
        env: &Env,
        level: usize,
    ) -> Result<(u64, Shape), CelRejection> {
        let namespace = match c.target.as_deref().map(|t| &t.expr) {
            Some(Expr::Ident(ns)) if !env.iter().any(|(n, _)| n == ns) => Some(ns.as_str()),
            _ => None,
        };
        if let Some(ns) = namespace {
            if !NAMESPACES.contains(&ns) {
                return Err(CelRejection::Parse);
            }
            return self.qualified(&format!("{ns}.{}", c.func_name), c, env, level);
        }
        if !STANDARD_BUILTINS.contains(&c.func_name.as_str()) {
            return Err(CelRejection::Parse);
        }
        let operands: Vec<&IdedExpr> = c.target.as_deref().into_iter().chain(&c.args).collect();
        let (cost, shapes) = self.eval_all(operands.iter().copied(), env, level)?;
        let (extra, shape) = match (c.func_name.as_str(), shapes.as_slice(), operands.as_slice()) {
            ("size" | "int" | "uint" | "double", [_], _) => (1, Shape::Scalar),
            ("contains", [s, t], _) => (
                s.weight().saturating_add(t.weight()).saturating_add(1),
                Shape::Scalar,
            ),
            ("startsWith" | "endsWith", [s, t], _) => {
                (s.weight().min(t.weight()).saturating_add(1), Shape::Scalar)
            }
            ("matches", [s, _], [_, pattern]) => (
                s.weight()
                    .saturating_mul(regex_states(pattern)?)
                    .saturating_add(1),
                Shape::Scalar,
            ),
            ("string", [x], _) => (x.weight().saturating_add(1), Shape::Str(x.weight())),
            _ => return Err(CelRejection::Parse),
        };
        Ok((cost.saturating_add(extra), shape))
    }

    fn qualified(
        &self,
        full: &str,
        c: &CallExpr,
        env: &Env,
        level: usize,
    ) -> Result<(u64, Shape), CelRejection> {
        if !ALLOWED_FUNCTIONS.contains(&full) {
            return Err(CelRejection::Parse);
        }
        let lim = self.limits;
        let (cost, shapes) = self.eval_all(&c.args, env, level)?;
        let (extra, shape) = match (full, shapes.as_slice(), c.args.as_slice()) {
            ("re.match", [_, text], [pattern, _]) => (
                text.weight()
                    .saturating_mul(regex_states(pattern)?)
                    .saturating_add(1),
                Shape::Scalar,
            ),
            ("re.find_all", [_, text], [pattern, _]) => {
                let len = text.weight();
                let count = len.min(lim.list_len);
                (
                    len.saturating_mul(regex_states(pattern)?)
                        .saturating_add(count),
                    Shape::List {
                        count,
                        elem: Box::new(Shape::Str(len)),
                        total: Some(len),
                    },
                )
            }
            ("re.replace", [_, text, replacement], [pattern, _, _]) => {
                let len = text.weight();
                let out = len
                    .saturating_mul(replacement.weight().max(1))
                    .min(lim.max_result_bytes);
                (
                    len.saturating_mul(regex_states(pattern)?)
                        .saturating_add(out),
                    Shape::Str(out),
                )
            }
            ("json.parse", [s], _) => {
                let len = s.weight().min(lim.json_arg_bytes);
                (len.saturating_add(1), Shape::Dyn(len))
            }
            ("json.stringify", [v], _) => (
                v.weight().saturating_add(1),
                Shape::Str(
                    v.weight()
                        .saturating_mul(JSON_ESCAPE_FACTOR)
                        .min(lim.max_result_bytes),
                ),
            ),
            ("json.schema_valid", [_, value], [schema, _]) => {
                let src = literal_str(schema).ok_or(CelRejection::DynamicSchema)?;
                let schema = serde_json::from_str::<serde_json::Value>(src)
                    .map_err(|_| CelRejection::Parse)?;
                if !schema_supported(&schema) {
                    return Err(CelRejection::UnsupportedSchemaKeyword);
                }
                (
                    value
                        .weight()
                        .saturating_add(to_u64(src.len()))
                        .saturating_add(1),
                    Shape::Scalar,
                )
            }
            ("url.extract", [s], _) => {
                let len = s.weight();
                (
                    len.saturating_add(1),
                    Shape::List {
                        count: (len / MIN_URL_BYTES).min(lim.list_len),
                        elem: Box::new(Shape::Str(len)),
                        total: Some(len),
                    },
                )
            }
            ("url.is_valid", [s], _) => (s.weight().saturating_add(1), Shape::Scalar),
            ("url.domain", [s], _) => (s.weight().saturating_add(1), Shape::Str(s.weight())),
            ("code.detect" | "code.languages", [s], _) => (
                s.weight()
                    .saturating_mul(CODE_SCAN_FACTOR)
                    .saturating_add(1),
                Shape::List {
                    count: CODE_LANGUAGES,
                    elem: Box::new(Shape::Str(LANGUAGE_NAME_BYTES)),
                    total: Some(CODE_LANGUAGES * LANGUAGE_NAME_BYTES),
                },
            ),
            ("code.contains_language", [s, langs] | [s, langs, _], _) => (
                s.weight()
                    .saturating_mul(CODE_SCAN_FACTOR)
                    .saturating_add(langs.weight())
                    .saturating_add(1),
                Shape::Scalar,
            ),
            ("text.contains_any" | "text.contains_all", [s, words], _) => (
                s.weight().saturating_add(words.weight()).saturating_add(1),
                Shape::Scalar,
            ),
            ("text.word_count" | "text.char_count", [s], _) => {
                (s.weight().saturating_add(1), Shape::Scalar)
            }
            ("text.lower" | "text.trim", [s], _) => {
                (s.weight().saturating_add(1), Shape::Str(s.weight()))
            }
            ("text.upper", [s], _) => (
                s.weight().saturating_add(1),
                Shape::Str(s.weight().saturating_mul(UPPERCASE_EXPANSION)),
            ),
            _ => return Err(CelRejection::Parse),
        };
        Ok((cost.saturating_add(extra), shape))
    }

    fn comprehension(
        &self,
        c: &ComprehensionExpr,
        env: &Env,
        level: usize,
    ) -> Result<(u64, Shape), CelRejection> {
        if !is_input_path(&c.iter_range) {
            return Err(CelRejection::ComprehensionOverDerivedList);
        }
        let nested = level + 1;
        if nested > self.limits.max_comprehension_nesting {
            return Err(CelRejection::NestedComprehension);
        }
        let (range_cost, range) = self.eval(&c.iter_range, env, level)?;
        let (count, elem, total) = self.iteration_view(range)?;
        let (init_cost, init) = self.eval(&c.accu_init, env, level)?;
        let accu = match init {
            Shape::List { .. } => Shape::List {
                count,
                elem: Box::new(elem.clone()),
                total,
            },
            other => other,
        };
        let body = |element: Shape| self.loop_cost(c, env, element, &accu, nested);
        let per_max = body(elem.clone())?;
        let mut iteration = count.saturating_mul(per_max);
        if let Some(total) = total {
            let per_zero = body(elem.zero())?;
            let per_total = body(elem.capped(total))?;
            let affine = count
                .saturating_mul(per_zero)
                .saturating_add(per_total.saturating_sub(per_zero));
            iteration = iteration.min(affine);
        }
        let mut result_env = env.clone();
        result_env.push((c.accu_var.clone(), accu));
        let (result_cost, result) = self.eval(&c.result, &result_env, nested)?;
        let cost = range_cost
            .saturating_add(init_cost)
            .saturating_add(iteration)
            .saturating_add(result_cost);
        Ok((cost, result))
    }

    fn iteration_view(&self, range: Shape) -> Result<(u64, Shape, Option<u64>), CelRejection> {
        match range {
            Shape::List { count, elem, total } => Ok((count, *elem, total)),
            Shape::Dyn(bytes) => Ok((bytes.min(self.limits.list_len), Shape::Dyn(bytes), None)),
            _ => Err(CelRejection::Parse),
        }
    }

    fn loop_cost(
        &self,
        c: &ComprehensionExpr,
        env: &Env,
        element: Shape,
        accu: &Shape,
        nested: usize,
    ) -> Result<u64, CelRejection> {
        let mut inner = env.clone();
        inner.push((c.iter_var.clone(), element.clone()));
        if let Some(second) = &c.iter_var2 {
            inner.push((second.clone(), element));
        }
        inner.push((c.accu_var.clone(), accu.clone()));
        let (cond, _) = self.eval(&c.loop_cond, &inner, nested)?;
        let (step, _) = self.eval(&c.loop_step, &inner, nested)?;
        Ok(cond.saturating_add(step))
    }
}

fn literal_shape(v: &Val) -> Shape {
    match v {
        Val::String(s) => Shape::Str(to_u64(s.len())),
        Val::Bytes(b) => Shape::Str(to_u64(b.len())),
        Val::Boolean(_) | Val::Int(_) | Val::UInt(_) | Val::Double(_) | Val::Null => Shape::Scalar,
    }
}

fn field_of(operand: &Shape, field: &str) -> Result<Shape, CelRejection> {
    match operand {
        Shape::Fields(fields) => fields
            .iter()
            .find(|(n, _)| *n == field)
            .map(|(_, s)| s.clone())
            .ok_or(CelRejection::Parse),
        Shape::Dyn(bytes) => Ok(Shape::Dyn(*bytes)),
        _ => Err(CelRejection::Parse),
    }
}

fn element_of(container: &Shape) -> Result<Shape, CelRejection> {
    match container {
        Shape::List { elem, .. } => Ok((**elem).clone()),
        Shape::Dyn(bytes) => Ok(Shape::Dyn(*bytes)),
        _ => Err(CelRejection::Parse),
    }
}
