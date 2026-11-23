//! The filter language of alert routes and silences (design §8.22): a small CEL subset over
//! `alert_type`, `level`, `org` and `team`. A source is admitted by walking its syntax tree
//! before it is saved, so what runs is bounded by construction: a few string comparisons, no
//! loops, no calls beyond three string tests with a literal argument.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use cel_interpreter::{Context, Value};
use cel_parser::Parser;
use cel_parser::ast::{Expr, IdedExpr, operators};
use cel_parser::reference::Val;
use litellm_domain::alerting::{Alert, Level};
use litellm_ports::alerting::{AlertFilter, FilterRejection};

const MAX_SOURCE_BYTES: usize = 512;
const MAX_NODES: usize = 64;
const MAX_CACHED: usize = 256;
const PARSE_STACK_BYTES: usize = 8 * 1024 * 1024;
const VARIABLES: [&str; 4] = ["alert_type", "level", "org", "team"];
const STRING_TESTS: [&str; 3] = ["startsWith", "endsWith", "contains"];

#[derive(Default)]
pub struct CelAlertFilter {
    parsed: Mutex<HashMap<String, Arc<IdedExpr>>>,
}

impl CelAlertFilter {
    pub fn new() -> CelAlertFilter {
        CelAlertFilter::default()
    }

    fn parse(source: &str) -> Result<IdedExpr, FilterRejection> {
        if source.len() > MAX_SOURCE_BYTES {
            return Err(FilterRejection::TooLong(MAX_SOURCE_BYTES));
        }
        let expr = parse_contained(source)?;
        let mut nodes = 0;
        admit(&expr, &mut nodes)?;
        Ok(expr)
    }

    fn program(&self, source: &str) -> Result<Arc<IdedExpr>, FilterRejection> {
        if let Some(found) = self
            .parsed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(source)
        {
            return Ok(Arc::clone(found));
        }
        let expr = Arc::new(Self::parse(source)?);
        let mut cache = self.parsed.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.len() >= MAX_CACHED {
            cache.clear();
        }
        cache.insert(source.to_owned(), Arc::clone(&expr));
        Ok(expr)
    }
}

/// The parser panics on some malformed input, so it runs on its own thread: a panic there is a
/// rejected source, never a crashed router.
fn parse_contained(source: &str) -> Result<IdedExpr, FilterRejection> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(PARSE_STACK_BYTES)
            .spawn_scoped(scope, || {
                Parser::new()
                    .parse(source)
                    .map_err(|_| FilterRejection::Parse)
            })
            .map_err(|_| FilterRejection::Parse)?
            .join()
            .map_err(|_| FilterRejection::Parse)?
    })
}

fn literal_string(expr: &IdedExpr) -> bool {
    matches!(&expr.expr, Expr::Literal(Val::String(_)))
}

fn admit(expr: &IdedExpr, nodes: &mut usize) -> Result<(), FilterRejection> {
    *nodes += 1;
    if *nodes > MAX_NODES {
        return Err(FilterRejection::TooLarge(MAX_NODES));
    }
    match &expr.expr {
        Expr::Literal(Val::String(_) | Val::Boolean(_)) => Ok(()),
        Expr::Ident(name) if VARIABLES.contains(&name.as_str()) => Ok(()),
        Expr::Ident(_) => Err(FilterRejection::UnknownVariable),
        Expr::List(list) => {
            *nodes += list.elements.len();
            if !list.elements.iter().all(literal_string) || *nodes > MAX_NODES {
                return Err(FilterRejection::Unsupported);
            }
            Ok(())
        }
        Expr::Call(call) => match (call.target.as_deref(), call.func_name.as_str()) {
            (
                None,
                operators::EQUALS
                | operators::NOT_EQUALS
                | operators::LOGICAL_AND
                | operators::LOGICAL_OR
                | operators::LOGICAL_NOT
                | operators::IN,
            ) => call.args.iter().try_for_each(|arg| admit(arg, nodes)),
            (Some(target), name) if STRING_TESTS.contains(&name) => {
                let [argument] = call.args.as_slice() else {
                    return Err(FilterRejection::Unsupported);
                };
                if !literal_string(argument) {
                    return Err(FilterRejection::Unsupported);
                }
                admit(target, nodes)
            }
            _ => Err(FilterRejection::Unsupported),
        },
        _ => Err(FilterRejection::Unsupported),
    }
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Low => "low",
        Level::Medium => "medium",
        Level::High => "high",
    }
}

fn text(value: String) -> Value {
    Value::String(Arc::new(value))
}

impl AlertFilter for CelAlertFilter {
    fn check(&self, source: &str) -> Result<(), FilterRejection> {
        Self::parse(source).map(|_| ())
    }

    fn passes(&self, source: &str, alert: &Alert) -> bool {
        let Ok(expr) = self.program(source) else {
            return false;
        };
        let mut ctx = Context::default();
        ctx.add_variable_from_value("alert_type", text(alert.alert_type.name().to_owned()));
        ctx.add_variable_from_value("level", text(level_name(alert.level).to_owned()));
        ctx.add_variable_from_value(
            "org",
            text(alert.org.map_or_else(String::new, |org| org.to_string())),
        );
        ctx.add_variable_from_value(
            "team",
            text(alert.team.map_or_else(String::new, |team| team.to_string())),
        );
        matches!(Value::resolve(&expr, &ctx), Ok(Value::Bool(true)))
    }
}
