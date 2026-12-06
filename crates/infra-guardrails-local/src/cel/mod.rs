//! `cel_rule` (§8.20.8): a program written in CEL decides allow, block, flag or modify. The
//! program is admitted by the static cost estimator when the instance is saved, its input is
//! bounded before it runs, and it runs on a bounded pool whose deadlines abandon an
//! evaluation the interpreter cannot interrupt.

mod alert_filter;
mod functions;
mod policy;
mod pool;

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::sync::{Arc, Mutex, PoisonError};

use cel_interpreter::objects::Key;
use cel_interpreter::{Context, ExecutionError, Value};
use cel_parser::Parser;
use cel_parser::ast::{CallExpr, EntryExpr, Expr, IdedExpr};
use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::cel_cost::{
    CelLimits, CelProgramInfo, CelRejection, check_program,
};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, McpPayload, OnOversize, RequestFacts, Role, ScanScope, TextRef,
};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, GuardrailEdits, TextEdit,
    Verdict,
};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::{Deserialize, Serialize};

pub use alert_filter::CelAlertFilter;
use functions::{Library, RANGE_GUARD, register};
pub use policy::{ParseRefused, Parsed, PolicyCelConfig, PolicyCelRunner};
pub use pool::{EvalPool, PoolConfig, PoolError, PoolStats};

const NAME: &str = "cel_rule";
const CATEGORY: &str = "cel_rule";
const DEFAULT_BLOCK_REASON: &str = "the request was blocked by a rule";
const PARSE_STACK_BYTES: usize = 64 * 1024 * 1024;
const MAX_RULES: usize = 100;
const MAX_METADATA_KEYS: usize = 32;
const MAX_METADATA_KEY_BYTES: usize = 128;
const MAX_CACHED_PROGRAMS: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RuleAction {
    Allow,
    Block,
    Flag,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleConfig {
    when: String,
    action: RuleAction,
    #[serde(default)]
    reason: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    program: Option<String>,
    rules: Option<Vec<RuleConfig>>,
    #[serde(default)]
    request_metadata_keys: Vec<String>,
    max_cost: Option<u64>,
}

enum Source {
    Program(String),
    Rules(Vec<RuleConfig>),
}

struct Settings {
    source: Source,
    metadata_keys: Vec<String>,
    limits: CelLimits,
    on_oversize: OnOversize,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let scan = ScanScope::from_params(&cfg.config).map_err(|error| invalid(error.0))?;
    let mut limits = CelLimits::default();
    if let Some(max_cost) = wire.max_cost {
        if max_cost == 0 || max_cost > limits.max_cost {
            return Err(invalid("max_cost"));
        }
        limits.max_cost = max_cost;
    }
    if wire.request_metadata_keys.len() > MAX_METADATA_KEYS
        || wire
            .request_metadata_keys
            .iter()
            .any(|key| key.is_empty() || key.len() > MAX_METADATA_KEY_BYTES)
    {
        return Err(invalid("request_metadata_keys"));
    }
    let source = match (wire.program, wire.rules) {
        (Some(program), None) if !program.trim().is_empty() => Source::Program(program),
        (None, Some(rules)) if !rules.is_empty() && rules.len() <= MAX_RULES => {
            Source::Rules(rules)
        }
        (None, Some(_)) => return Err(invalid("rules")),
        _ => return Err(invalid("program")),
    };
    Ok(Settings {
        source,
        metadata_keys: wire.request_metadata_keys,
        limits,
        on_oversize: scan.on_oversize,
    })
}

fn rejected(path: &str, rejection: &CelRejection) -> ConfigError {
    ConfigError::Rejected {
        path: path.to_owned(),
        reason: rejection.to_string(),
    }
}

struct Rule {
    when: IdedExpr,
    action: RuleAction,
    reason: String,
}

enum Form {
    Expression(IdedExpr),
    Rules(Vec<Rule>),
}

struct Compiled {
    form: Form,
}

fn guard_ranges(e: &mut IdedExpr) {
    match &mut e.expr {
        Expr::Unspecified | Expr::Ident(_) | Expr::Literal(_) => {}
        Expr::Call(call) => {
            if let Some(target) = call.target.as_deref_mut() {
                guard_ranges(target);
            }
            call.args.iter_mut().for_each(guard_ranges);
        }
        Expr::Comprehension(c) => {
            guard_ranges(&mut c.accu_init);
            guard_ranges(&mut c.loop_cond);
            guard_ranges(&mut c.loop_step);
            guard_ranges(&mut c.result);
            guard_ranges(&mut c.iter_range);
            let range = std::mem::take(&mut *c.iter_range);
            *c.iter_range = IdedExpr {
                id: range.id,
                expr: Expr::Call(CallExpr {
                    func_name: RANGE_GUARD.to_owned(),
                    target: None,
                    args: vec![range],
                }),
            };
        }
        Expr::List(list) => list.elements.iter_mut().for_each(guard_ranges),
        Expr::Map(map) => map
            .entries
            .iter_mut()
            .for_each(|entry| guard_entry(&mut entry.expr)),
        Expr::Struct(s) => s
            .entries
            .iter_mut()
            .for_each(|entry| guard_entry(&mut entry.expr)),
        Expr::Select(select) => guard_ranges(&mut select.operand),
    }
}

fn guard_entry(entry: &mut EntryExpr) {
    match entry {
        EntryExpr::MapEntry(e) => {
            guard_ranges(&mut e.key);
            guard_ranges(&mut e.value);
        }
        EntryExpr::StructField(f) => guard_ranges(&mut f.value),
    }
}

/// The program admitted by the static check, parsed again for evaluation with every
/// comprehension range routed through the guard that keeps the interpreter off its
/// unimplemented paths.
fn admit(src: &str, limits: &CelLimits) -> Result<(IdedExpr, CelProgramInfo), CelRejection> {
    let info = check_program(src, limits)?;
    let mut expr = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(PARSE_STACK_BYTES)
            .spawn_scoped(scope, || {
                Parser::new().parse(src).map_err(|_| CelRejection::Parse)
            })
            .map_err(|_| CelRejection::Parse)?
            .join()
            .map_err(|_| CelRejection::Parse)?
    })?;
    guard_ranges(&mut expr);
    Ok((expr, info))
}

fn compile(settings: &Settings) -> Result<Compiled, ConfigError> {
    let limits = &settings.limits;
    let form = match &settings.source {
        Source::Program(src) => Form::Expression(
            admit(src, limits)
                .map(|(expr, _)| expr)
                .map_err(|r| rejected("program", &r))?,
        ),
        Source::Rules(rules) => {
            let mut total = 0u64;
            let mut compiled = Vec::with_capacity(rules.len());
            for (i, rule) in rules.iter().enumerate() {
                let (when, info) = admit(&rule.when, limits)
                    .map_err(|r| rejected(&format!("rules[{i}].when"), &r))?;
                total = total.saturating_add(info.cost);
                compiled.push(Rule {
                    when,
                    action: rule.action,
                    reason: rule.reason.clone(),
                });
            }
            if total > limits.max_cost {
                let over = CelRejection::CostExceeded {
                    cost: total,
                    max: limits.max_cost,
                };
                return Err(rejected("rules", &over));
            }
            Form::Rules(compiled)
        }
    };
    Ok(Compiled { form })
}

#[derive(Serialize)]
struct ToolCallView {
    name: String,
    #[serde(serialize_with = "functions::serialize_json")]
    arguments: serde_json::Value,
}

#[derive(Serialize)]
struct MessageView {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct ImageView {
    media_type: String,
    size_bytes: u64,
}

#[derive(Serialize)]
struct McpView {
    server: String,
    tool: String,
    #[serde(serialize_with = "functions::serialize_json")]
    arguments: serde_json::Value,
    #[serde(serialize_with = "functions::serialize_json")]
    result: serde_json::Value,
}

#[derive(Serialize)]
struct InputView {
    texts: Vec<String>,
    tool_calls: Vec<ToolCallView>,
    structured_messages: Vec<MessageView>,
    images: Vec<ImageView>,
    mcp: McpView,
}

#[derive(Serialize)]
struct RequestView {
    model: String,
    user_id: String,
    team_id: String,
    end_user_id: String,
    tags: Vec<String>,
    metadata: BTreeMap<String, String>,
}

fn request_view(input: &GuardrailInput, facts: &RequestFacts, allowed: &[String]) -> RequestView {
    RequestView {
        model: facts
            .model
            .clone()
            .unwrap_or_else(|| input.model.to_string()),
        user_id: facts.user.map(|id| id.to_string()).unwrap_or_default(),
        team_id: facts.team.map(|id| id.to_string()).unwrap_or_default(),
        end_user_id: facts.end_user.clone().unwrap_or_default(),
        tags: facts.tags.clone(),
        metadata: facts
            .metadata
            .iter()
            .filter(|(key, _)| allowed.contains(key))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    }
}

struct Position {
    index: usize,
    kept: Option<usize>,
}

struct Shown {
    input: InputView,
    positions: Vec<Position>,
}

enum Bound {
    Shown(Box<Shown>),
    Skip,
    Refuse,
}

struct ByteCount(usize);

impl io::Write for ByteCount {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_len(value: &serde_json::Value) -> usize {
    let mut counter = ByteCount(0);
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => counter.0,
        Err(_) => usize::MAX,
    }
}

fn as_usize(n: u64) -> usize {
    usize::try_from(n).unwrap_or(usize::MAX)
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Other => "other",
    }
}

fn char_floor(text: &str, at: usize) -> usize {
    (0..=at.min(text.len()))
        .rev()
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(0)
}

fn within_budget<'a>(
    items: impl Iterator<Item = (usize, &'a str)>,
    budget: usize,
) -> Vec<(usize, &'a str, bool)> {
    let mut remaining = budget;
    let mut kept = Vec::new();
    for (index, text) in items {
        if text.len() <= remaining {
            remaining -= text.len();
            kept.push((index, text, false));
            continue;
        }
        let cut = char_floor(text, remaining);
        if cut > 0 {
            kept.push((index, text.get(..cut).unwrap_or_default(), true));
        }
        break;
    }
    kept
}

fn show(input: &GuardrailInput, limits: &CelLimits) -> Shown {
    let list_len = as_usize(limits.list_len);
    let budget = as_usize(limits.texts_total_bytes);
    let texts = within_budget(
        input
            .texts
            .iter()
            .take(list_len)
            .enumerate()
            .map(|(i, t)| (i, t.text.as_str())),
        budget,
    );
    let messages = input.structured_messages.as_deref().unwrap_or_default();
    let shown_messages = within_budget(
        messages
            .iter()
            .take(list_len)
            .enumerate()
            .map(|(i, m)| (i, m.text.as_str())),
        budget,
    );
    let (arguments, result) = match input.mcp.as_ref().map(|m| &m.payload) {
        Some(McpPayload::Arguments(v)) => (v.clone(), serde_json::Value::Null),
        Some(McpPayload::Result(v)) => (serde_json::Value::Null, v.clone()),
        None => (serde_json::Value::Null, serde_json::Value::Null),
    };
    Shown {
        positions: texts
            .iter()
            .map(|(index, shown, cut)| Position {
                index: *index,
                kept: cut.then_some(shown.len()),
            })
            .collect(),
        input: InputView {
            texts: texts.iter().map(|(_, t, _)| (*t).to_owned()).collect(),
            tool_calls: input
                .tool_calls
                .iter()
                .take(list_len)
                .map(|call| ToolCallView {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                })
                .collect(),
            structured_messages: shown_messages
                .iter()
                .filter_map(|(index, content, _)| {
                    messages.get(*index).map(|m| MessageView {
                        role: role_name(m.role),
                        content: (*content).to_owned(),
                    })
                })
                .collect(),
            images: input
                .images
                .iter()
                .take(list_len)
                .map(|image| ImageView {
                    media_type: image.media_type.clone().unwrap_or_default(),
                    size_bytes: image.size_bytes.unwrap_or_default(),
                })
                .collect(),
            mcp: McpView {
                server: input
                    .mcp
                    .as_ref()
                    .map(|m| m.server.clone())
                    .unwrap_or_default(),
                tool: input
                    .mcp
                    .as_ref()
                    .map(|m| m.tool.clone())
                    .unwrap_or_default(),
                arguments,
                result,
            },
        },
    }
}

fn oversize(input: &GuardrailInput, limits: &CelLimits) -> (bool, bool) {
    let list_len = as_usize(limits.list_len);
    let budget = as_usize(limits.texts_total_bytes);
    let json_budget = as_usize(limits.json_arg_bytes);
    let messages = input.structured_messages.as_deref().unwrap_or_default();
    let lists = input
        .texts
        .len()
        .max(input.tool_calls.len())
        .max(messages.len())
        .max(input.images.len())
        > list_len;
    let texts = input.texts.iter().map(|t| t.text.len()).sum::<usize>() > budget
        || messages.iter().map(|m| m.text.len()).sum::<usize>() > budget;
    let json = input
        .tool_calls
        .iter()
        .any(|call| json_len(&call.arguments) > json_budget)
        || input.mcp.as_ref().is_some_and(|m| match &m.payload {
            McpPayload::Arguments(v) | McpPayload::Result(v) => json_len(v) > json_budget,
        });
    (lists || texts, json)
}

fn bound(input: &GuardrailInput, limits: &CelLimits, on_oversize: OnOversize) -> Bound {
    let (truncatable, json_over) = oversize(input, limits);
    if !truncatable && !json_over {
        return Bound::Shown(Box::new(show(input, limits)));
    }
    match on_oversize {
        OnOversize::FailClosed => Bound::Refuse,
        OnOversize::Skip => Bound::Skip,
        OnOversize::EvaluatePrefix if json_over => Bound::Refuse,
        OnOversize::EvaluatePrefix => Bound::Shown(Box::new(show(input, limits))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Allow,
    Block,
    Flag,
    Modify,
}

struct Decision {
    action: Action,
    reason: String,
    texts: Option<Vec<String>>,
}

impl Decision {
    fn simple(action: Action, reason: String) -> Decision {
        Decision {
            action,
            reason,
            texts: None,
        }
    }
}

struct EvalError(&'static str);

impl EvalError {
    fn of(error: &ExecutionError) -> EvalError {
        EvalError(match error {
            ExecutionError::FunctionError { .. } => "function",
            ExecutionError::NoSuchKey(_) | ExecutionError::UndeclaredReference(_) => "reference",
            ExecutionError::DivisionByZero(_)
            | ExecutionError::RemainderByZero(_)
            | ExecutionError::Overflow(..) => "arithmetic",
            _ => "type",
        })
    }
}

fn decision_of(value: Value, max_bytes: usize) -> Result<Decision, EvalError> {
    let Value::Map(map) = value else {
        return Err(EvalError("result_shape"));
    };
    let mut action = None;
    let mut reason = String::new();
    let mut texts = None;
    for (key, item) in map.map.iter() {
        match (key, item) {
            (Key::String(name), Value::String(s)) if name.as_str() == "action" => {
                action = Some(match s.as_str() {
                    "allow" => Action::Allow,
                    "block" => Action::Block,
                    "flag" => Action::Flag,
                    "modify" => Action::Modify,
                    _ => return Err(EvalError("action")),
                });
            }
            (Key::String(name), Value::String(s)) if name.as_str() == "reason" => {
                reason = s.to_string()
            }
            (Key::String(name), Value::List(list)) if name.as_str() == "texts" => {
                texts = Some(
                    list.iter()
                        .map(|t| match t {
                            Value::String(s) => Ok(s.to_string()),
                            _ => Err(EvalError("result_shape")),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            _ => return Err(EvalError("result_shape")),
        }
    }
    let size = reason.len() + texts.iter().flatten().map(String::len).sum::<usize>();
    if size > max_bytes {
        return Err(EvalError("result_size"));
    }
    match (action.ok_or(EvalError("action"))?, texts) {
        (Action::Modify, Some(texts)) => Ok(Decision {
            action: Action::Modify,
            reason,
            texts: Some(texts),
        }),
        (Action::Modify, None) | (_, Some(_)) => Err(EvalError("result_shape")),
        (action, None) => Ok(Decision::simple(action, reason)),
    }
}

struct EvalJob {
    compiled: Arc<Compiled>,
    library: Arc<Library>,
    input: InputView,
    request: RequestView,
    direction: &'static str,
    max_result_bytes: usize,
}

fn evaluate(job: &EvalJob) -> Result<Decision, EvalError> {
    let mut ctx = Context::default();
    register(&mut ctx, &job.library);
    ctx.add_variable("input", &job.input)
        .map_err(|_| EvalError("input"))?;
    ctx.add_variable("request", &job.request)
        .map_err(|_| EvalError("input"))?;
    ctx.add_variable_from_value(
        "direction",
        Value::String(Arc::new(job.direction.to_owned())),
    );
    match &job.compiled.form {
        Form::Expression(expr) => {
            let value = Value::resolve(expr, &ctx).map_err(|e| EvalError::of(&e))?;
            decision_of(value, job.max_result_bytes)
        }
        Form::Rules(rules) => {
            for rule in rules {
                match Value::resolve(&rule.when, &ctx).map_err(|e| EvalError::of(&e))? {
                    Value::Bool(true) => {
                        let action = match rule.action {
                            RuleAction::Allow => Action::Allow,
                            RuleAction::Block => Action::Block,
                            RuleAction::Flag => Action::Flag,
                        };
                        return Ok(Decision::simple(action, rule.reason.clone()));
                    }
                    Value::Bool(false) => {}
                    _ => return Err(EvalError("rule_condition")),
                }
            }
            Ok(Decision::simple(Action::Allow, String::new()))
        }
    }
}

fn label() -> Vec<DetectionLabel> {
    DetectionLabel::new(CATEGORY).into_iter().collect()
}

fn edits_of(
    texts: Vec<String>,
    input: &GuardrailInput,
    positions: &[Position],
) -> Result<Verdict, DriverFailure> {
    if texts.len() != positions.len() {
        return Err(DriverFailure::Error);
    }
    let mut edits = Vec::new();
    for (replacement, position) in texts.into_iter().zip(positions) {
        let Some(TextRef { path, text }) = input.texts.get(position.index) else {
            return Err(DriverFailure::Error);
        };
        let shown = match position.kept {
            Some(kept) => text.get(..kept),
            None => Some(text.as_str()),
        };
        if shown == Some(replacement.as_str()) {
            continue;
        }
        edits.push(TextEdit {
            path: path.clone(),
            span: position.kept.map(|kept| 0..kept),
            replacement,
        });
    }
    if edits.is_empty() {
        return Ok(Verdict::Allow);
    }
    Ok(Verdict::Modify(GuardrailEdits {
        texts: edits,
        ..GuardrailEdits::default()
    }))
}

fn verdict_of(
    decision: Decision,
    input: &GuardrailInput,
    positions: &[Position],
) -> Result<Verdict, DriverFailure> {
    match decision.action {
        Action::Allow => Ok(Verdict::Allow),
        Action::Flag => Ok(Verdict::Flag(Detection {
            categories: label(),
            score: None,
            entities: Vec::new(),
        })),
        Action::Block => Ok(Verdict::Block(Blocked {
            guardrail: NAME.to_owned(),
            reason: if decision.reason.is_empty() {
                DEFAULT_BLOCK_REASON.to_owned()
            } else {
                decision.reason
            },
            categories: label(),
            detection: None,
            presentation: BlockPresentation::Error {
                status: BlockStatus::BadRequest,
            },
        })),
        Action::Modify => edits_of(decision.texts.unwrap_or_default(), input, positions),
    }
}

pub struct CelRuleDriver {
    pool: Arc<EvalPool>,
    library: Arc<Library>,
    programs: Mutex<HashMap<litellm_domain::ids::GuardrailId, (serde_json::Value, Arc<Compiled>)>>,
}

impl Default for CelRuleDriver {
    fn default() -> CelRuleDriver {
        CelRuleDriver::new()
    }
}

impl CelRuleDriver {
    pub fn new() -> CelRuleDriver {
        CelRuleDriver::with_pool(Arc::new(EvalPool::new(PoolConfig::default())))
    }

    pub fn with_pool(pool: Arc<EvalPool>) -> CelRuleDriver {
        CelRuleDriver {
            pool,
            library: Arc::new(Library::new(CelLimits::default())),
            programs: Mutex::new(HashMap::new()),
        }
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    fn compiled(
        &self,
        cfg: &ResolvedGuardrail,
        settings: &Settings,
    ) -> Result<Arc<Compiled>, ConfigError> {
        {
            let programs = self.programs.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((config, compiled)) = programs.get(&cfg.id)
                && *config == cfg.config
            {
                return Ok(Arc::clone(compiled));
            }
        }
        let compiled = Arc::new(compile(settings)?);
        let mut programs = self.programs.lock().unwrap_or_else(PoisonError::into_inner);
        if programs.len() >= MAX_CACHED_PROGRAMS {
            programs.clear();
        }
        programs.insert(cfg.id, (cfg.config.clone(), Arc::clone(&compiled)));
        Ok(compiled)
    }

    async fn run(&self, cx: &GuardrailCx<'_>) -> Result<Verdict, DriverFailure> {
        let settings = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
        let compiled = self
            .compiled(cx.cfg, &settings)
            .map_err(|_| DriverFailure::Error)?;
        let shown = match bound(cx.input, &settings.limits, settings.on_oversize) {
            Bound::Shown(shown) => *shown,
            Bound::Skip => return Ok(Verdict::Allow),
            Bound::Refuse => return Err(DriverFailure::ForcedClosed),
        };
        let job = EvalJob {
            compiled,
            library: Arc::clone(&self.library),
            request: request_view(cx.input, cx.request, &settings.metadata_keys),
            direction: match cx.input.direction {
                Direction::Request => "request",
                Direction::Response => "response",
            },
            max_result_bytes: as_usize(settings.limits.max_result_bytes),
            input: shown.input,
        };
        let outcome = self
            .pool
            .run(move || evaluate(&job))
            .await
            .map_err(|error| match error {
                PoolError::Saturated => DriverFailure::Unreachable,
                PoolError::HardDeadline | PoolError::Failed => DriverFailure::Error,
            })?;
        let decision = outcome.map_err(|EvalError(kind)| {
            tracing::warn!(guardrail = %cx.cfg.id, kind, "cel rule evaluation failed");
            DriverFailure::Error
        })?;
        verdict_of(decision, cx.input, &shown.positions)
    }
}

impl GuardrailDriver for CelRuleDriver {
    fn name(&self) -> &'static str {
        NAME
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&Mode::ALL)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(self.run(cx))
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).and_then(|s| compile(&s)).map(|_| ()) })
    }
}
