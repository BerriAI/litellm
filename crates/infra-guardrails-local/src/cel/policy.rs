//! The CEL runner of policy conditions (§8.23.2). The grammar's parser can panic on malformed
//! input, so every parse runs on a thread of its own and a panic is a parse failure, never a
//! crash of the caller. A parsed program runs on a second thread with a hard deadline, and the
//! number of evaluations in flight is capped, so an evaluation the interpreter cannot interrupt
//! is abandoned and still counted until its thread ends.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use cel_interpreter::{Context, Value};
use cel_parser::Parser;
use cel_parser::ast::IdedExpr;
use litellm_domain::guardrails::cel_cost::CelLimits;
use litellm_domain::platform::policy::condition::{
    CEL_MAX_SOURCE_BYTES, CelFailure, CelRunner, CelVars,
};
use serde::{Serialize, Serializer};
use serde_json::{Map, Value as Json};

use super::functions::{Library, register, serialize_json};
use super::{PARSE_STACK_BYTES, guard_ranges};

const EVAL_STACK_BYTES: usize = 16 * 1024 * 1024;
const MAX_CACHED_PROGRAMS: usize = 1024;

/// A program the grammar accepted.
pub struct Parsed(IdedExpr);

/// The grammar refused the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseRefused;

type ParseFn = fn(&str) -> Result<Parsed, ParseRefused>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyCelConfig {
    pub hard_deadline: Duration,
    pub max_in_flight: usize,
}

impl Default for PolicyCelConfig {
    fn default() -> PolicyCelConfig {
        PolicyCelConfig {
            hard_deadline: Duration::from_millis(250),
            max_in_flight: 32,
        }
    }
}

pub struct PolicyCelRunner {
    parse: ParseFn,
    library: Arc<Library>,
    programs: Mutex<HashMap<String, Arc<IdedExpr>>>,
    in_flight: Arc<AtomicUsize>,
    config: PolicyCelConfig,
}

impl PolicyCelRunner {
    /// The parser of the CEL grammar, the one a runner starts with.
    pub fn parse_with_grammar(source: &str) -> Result<Parsed, ParseRefused> {
        Parser::new()
            .parse(source)
            .map(Parsed)
            .map_err(|_| ParseRefused)
    }

    pub fn new(config: PolicyCelConfig) -> PolicyCelRunner {
        PolicyCelRunner::with_parser(config, PolicyCelRunner::parse_with_grammar)
    }

    /// A runner over another parser, so that a parser which panics can be put in its place.
    pub fn with_parser(config: PolicyCelConfig, parse: ParseFn) -> PolicyCelRunner {
        PolicyCelRunner {
            parse,
            library: Arc::new(Library::new(CelLimits::default())),
            programs: Mutex::new(HashMap::new()),
            in_flight: Arc::new(AtomicUsize::new(0)),
            config,
        }
    }

    fn program(&self, source: &str) -> Result<Arc<IdedExpr>, CelFailure> {
        if source.len() > CEL_MAX_SOURCE_BYTES {
            return Err(CelFailure::Parse);
        }
        if let Some(found) = self
            .programs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(source)
        {
            return Ok(Arc::clone(found));
        }
        let parse = self.parse;
        let parsed = thread::scope(|scope| {
            thread::Builder::new()
                .stack_size(PARSE_STACK_BYTES)
                .spawn_scoped(scope, || parse(source))
                .map_err(|_| CelFailure::Parse)?
                .join()
                .map_err(|_| {
                    tracing::error!("the CEL parser panicked on a policy condition");
                    CelFailure::Parse
                })?
                .map_err(|ParseRefused| CelFailure::Parse)
        })?;
        let mut expr = parsed.0;
        guard_ranges(&mut expr);
        let expr = Arc::new(expr);
        let mut cache = self.programs.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.len() >= MAX_CACHED_PROGRAMS {
            cache.clear();
        }
        cache.insert(source.to_owned(), Arc::clone(&expr));
        Ok(expr)
    }

    fn claim(&self) -> Option<InFlight> {
        let held = self.in_flight.fetch_add(1, Ordering::AcqRel);
        let slot = InFlight(Arc::clone(&self.in_flight));
        (held < self.config.max_in_flight).then_some(slot)
    }
}

struct InFlight(Arc<AtomicUsize>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct RequestView(Json);

impl Serialize for RequestView {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_json(&self.0, serializer)
    }
}

struct OwnedVars {
    model: Option<String>,
    tags: Vec<String>,
    team: Option<String>,
    key: Option<String>,
    org: Option<String>,
    route: Option<String>,
    metadata: Map<String, Json>,
}

impl OwnedVars {
    fn of(vars: &CelVars<'_>) -> OwnedVars {
        OwnedVars {
            model: vars.model.map(str::to_owned),
            tags: vars.tags.to_vec(),
            team: vars.team.map(str::to_owned),
            key: vars.key.map(str::to_owned),
            org: vars.org.map(str::to_owned),
            route: vars.route.map(str::to_owned),
            metadata: vars.metadata.clone(),
        }
    }
}

fn text(value: Option<String>) -> Value {
    value.map_or(Value::Null, |text| Value::String(Arc::new(text)))
}

fn run(program: &IdedExpr, library: &Arc<Library>, vars: OwnedVars) -> Result<bool, CelFailure> {
    let mut ctx = Context::default();
    register(&mut ctx, library);
    ctx.add_variable_from_value("model", text(vars.model));
    ctx.add_variable_from_value("team", text(vars.team));
    ctx.add_variable_from_value("key", text(vars.key));
    ctx.add_variable_from_value("org", text(vars.org));
    ctx.add_variable_from_value("route", text(vars.route));
    ctx.add_variable_from_value(
        "tags",
        Value::List(Arc::new(
            vars.tags
                .into_iter()
                .map(|tag| Value::String(Arc::new(tag)))
                .collect(),
        )),
    );
    let request = RequestView(Json::Object(vars.metadata));
    ctx.add_variable("request", &request)
        .map_err(|_| CelFailure::Execution)?;
    match Value::resolve(program, &ctx).map_err(|_| CelFailure::Execution)? {
        Value::Bool(verdict) => Ok(verdict),
        _ => Err(CelFailure::NotBoolean),
    }
}

impl CelRunner for PolicyCelRunner {
    fn eval(&self, program: &str, vars: &CelVars<'_>) -> Result<bool, CelFailure> {
        let expr = self.program(program)?;
        let slot = self.claim().ok_or(CelFailure::OverLimit)?;
        let owned = OwnedVars::of(vars);
        let library = Arc::clone(&self.library);
        let (tx, rx) = mpsc::channel();
        thread::Builder::new()
            .name("cel-policy".to_owned())
            .stack_size(EVAL_STACK_BYTES)
            .spawn(move || {
                let _slot = slot;
                let outcome = run(&expr, &library, owned);
                if tx.send(outcome).is_err() {
                    tracing::debug!("a policy condition finished after its caller gave up");
                }
            })
            .map_err(|_| CelFailure::OverLimit)?;
        match rx.recv_timeout(self.config.hard_deadline) {
            Ok(outcome) => outcome,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                tracing::warn!("a policy condition exceeded its hard deadline and was abandoned");
                Err(CelFailure::OverLimit)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                tracing::error!("a policy condition panicked while running");
                Err(CelFailure::Execution)
            }
        }
    }
}
