//! Background Responses at the application layer (design §8.18.4.1): the executions an instance
//! runs, the recording of their events, and the readers that poll or follow a resource that is
//! still being generated. The gateway executes every background Response itself, so a resource is
//! a row while it generates; its events are appended to `response_events` in batches and folded
//! into a partial output for pollers, and the settlement transaction ends it and drops them.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::ids::{ResponseId, TeamId};
use litellm_domain::responses::background::{
    CANCELLATION_UNCONFIRMED, GATEWAY_EXECUTION_LOST, GATEWAY_SHUTDOWN, Loss, is_generating,
};
use litellm_domain::state::response::{ResponseEvent, ResponseState};
use litellm_ports::responses::{
    CancelSubscription, EventWake, NewResponseRow, ResponseRow, ResponseStoreError,
};
use litellm_protocol::responses::{Item, is_content_kind};
use litellm_protocol::sse;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::{Ending, Event, ResponseStore, ResponsesService, corrupt};
use crate::inference::ClientStream;

const EVENT_OUTPUT_ITEM_DONE: &str = "response.output_item.done";
const EVENT_CREATED: &str = "response.created";
const OBJECT_RESPONSE: &str = "response";
/// The private envelope key that keeps the `sequence_number` of each output item and of the
/// closing event, so that a replay from the resource row numbers its events like the live stream.
pub const SEQ_KEY: &str = "x_litellm_seq";

/// Settings of background execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackgroundConfig {
    /// Executions one instance runs at once (`max_background_executions`); more are refused.
    pub max_executions: usize,
    /// How long a recorded event waits before its batch is written.
    pub flush_interval: Duration,
    /// Events that make a batch write at once.
    pub flush_batch: usize,
    /// How often a follower reads PostgreSQL when no wake-up arrives.
    pub poll_interval: Duration,
    /// Rows read from PostgreSQL at once.
    pub page: u32,
    /// How long a cancel request may go unanswered by the executor before recovery ends it.
    pub cancel_grace: Duration,
    /// Period of the sweep for unanswered cancel requests.
    pub sweep_interval: Duration,
    /// How long a cancel request waits for the executor to end the response before it answers
    /// with the state the response is in.
    pub cancel_wait: Duration,
}

impl Default for BackgroundConfig {
    fn default() -> BackgroundConfig {
        BackgroundConfig {
            max_executions: 256,
            flush_interval: Duration::from_millis(250),
            flush_batch: 64,
            poll_interval: Duration::from_secs(1),
            page: 256,
            cancel_grace: Duration::from_secs(10),
            sweep_interval: Duration::from_secs(2),
            cancel_wait: Duration::from_secs(5),
        }
    }
}

/// Why an execution was told to stop; the ending of the resource follows from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The client cancelled the response.
    Cancelled,
    /// The shutdown grace ran out.
    Shutdown,
}

/// One running background execution: the token that stops its upstream call and the reason.
#[derive(Debug)]
pub struct Execution {
    token: CancellationToken,
    stop: OnceLock<Stop>,
}

impl Execution {
    /// The token whose cancellation ends the upstream call of the execution.
    pub fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    /// Why the execution was stopped, `None` while nobody asked it to.
    pub fn stop(&self) -> Option<Stop> {
        self.stop.get().copied()
    }

    /// Stops the execution; the first reason stays.
    fn halt(&self, why: Stop) {
        self.stop.get_or_init(|| why);
        self.token.cancel();
    }
}

/// Why an execution cannot be started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveError {
    /// The instance already runs `max_executions`.
    Capacity,
    /// The instance is shutting down and takes no new execution.
    Closing,
}

/// The background executions one instance runs.
#[derive(Debug)]
pub struct BackgroundRegistry {
    max: usize,
    running: Mutex<BTreeMap<ResponseId, Arc<Execution>>>,
    closing: AtomicBool,
    idle: Notify,
}

/// A place in the registry, held for the whole execution; dropping it frees the place.
#[derive(Debug)]
pub struct Registration {
    id: ResponseId,
    execution: Arc<Execution>,
    registry: Arc<BackgroundRegistry>,
}

impl Registration {
    pub fn execution(&self) -> &Arc<Execution> {
        &self.execution
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let empty = {
            let mut running = self.registry.lock();
            running.remove(&self.id);
            running.is_empty()
        };
        if empty {
            self.registry.idle.notify_waiters();
        }
    }
}

impl BackgroundRegistry {
    pub fn new(max_executions: usize) -> Arc<BackgroundRegistry> {
        Arc::new(BackgroundRegistry {
            max: max_executions,
            running: Mutex::new(BTreeMap::new()),
            closing: AtomicBool::new(false),
            idle: Notify::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<ResponseId, Arc<Execution>>> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes a place for the execution of `id`.
    pub fn reserve(self: &Arc<Self>, id: ResponseId) -> Result<Registration, ReserveError> {
        if self.closing.load(Ordering::SeqCst) {
            return Err(ReserveError::Closing);
        }
        let execution = Arc::new(Execution {
            token: CancellationToken::new(),
            stop: OnceLock::new(),
        });
        let mut running = self.lock();
        if running.len() >= self.max {
            return Err(ReserveError::Capacity);
        }
        running.insert(id, Arc::clone(&execution));
        Ok(Registration {
            id,
            execution,
            registry: Arc::clone(self),
        })
    }

    /// Stops the execution of `id` when this instance runs it; whether it does.
    pub fn cancel(&self, id: &ResponseId) -> bool {
        let found = self.lock().get(id).cloned();
        found
            .map(|execution| execution.halt(Stop::Cancelled))
            .is_some()
    }

    /// How many executions run.
    pub fn running(&self) -> usize {
        self.lock().len()
    }

    /// Stops taking executions; the running ones go on.
    pub fn close(&self) {
        self.closing.store(true, Ordering::SeqCst);
    }

    /// Stops taking executions, waits up to `grace` for the running ones to end, and stops the
    /// ones still running: their upstream calls are cancelled and they settle on what they got.
    pub async fn drain(&self, grace: Duration) {
        self.close();
        if tokio::time::timeout(grace, self.until_idle()).await.is_ok() {
            return;
        }
        let remaining: Vec<Arc<Execution>> = self.lock().values().cloned().collect();
        tracing::warn!(
            event = "background_shutdown_grace_elapsed",
            running = remaining.len()
        );
        remaining
            .iter()
            .for_each(|execution| execution.halt(Stop::Shutdown));
    }

    async fn until_idle(&self) {
        loop {
            let woken = self.idle.notified();
            if self.lock().is_empty() {
                return;
            }
            woken.await;
        }
    }
}

/// Stops the local execution of every response whose cancellation another instance announces,
/// until the subscription is lost or `shutdown`; the caller subscribes again after a loss.
pub async fn listen_for_cancels<S: CancelSubscription>(
    mut subscription: S,
    registry: &BackgroundRegistry,
    shutdown: CancellationToken,
) {
    loop {
        let heard = tokio::select! {
            () = shutdown.cancelled() => return,
            heard = subscription.next() => heard,
        };
        let Some(id) = heard else {
            return;
        };
        if registry.cancel(&id) {
            tracing::info!(event = "background_cancel_delivered", response = %id);
        }
    }
}

/// The `sequence_number` of the output items and of the closing event of a finished background
/// Response, kept in its envelope.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeqTable {
    pub items: Vec<u64>,
    pub terminal: Option<u64>,
}

/// The event a frame of the executor's stream carries; frames without a `sequence_number`
/// (keepalives) are not events.
fn event_of(frame: &[u8]) -> Option<Event> {
    let text = std::str::from_utf8(frame).ok()?;
    let data = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join("\n");
    let data: Value = serde_json::from_str(&data).ok()?;
    let seq = data.get("sequence_number")?.as_u64()?;
    let kind = data.get("type")?.as_str()?.to_owned();
    Some(Event { seq, kind, data })
}

/// The SSE frame of an event.
fn frame_of(event: &Event) -> Option<Bytes> {
    sse::encode_event(Some(&event.kind), &event.data.to_string())
        .inspect_err(|error| tracing::error!(event = "background_frame_failed", ?error))
        .ok()
}

/// Appends the events of one execution to the store in batches and wakes the readers.
pub struct EventRecorder {
    store: Arc<dyn ResponseStore>,
    wake: Arc<dyn EventWake>,
    cfg: BackgroundConfig,
    team: TeamId,
    id: ResponseId,
}

async fn due(deadline: Option<Instant>) {
    match deadline {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

impl EventRecorder {
    /// Records the events of `frames` until the stream ends; a batch is written when it reaches
    /// `flush_batch` events or its first event has waited `flush_interval`, and at the end.
    pub async fn record(&self, mut frames: ClientStream) {
        let mut pending: Vec<Event> = Vec::new();
        let mut opened = false;
        let mut deadline: Option<Instant> = None;
        loop {
            tokio::select! {
                frame = frames.next() => {
                    let Some(frame) = frame else {
                        self.flush(&mut pending, &mut opened).await;
                        return;
                    };
                    let Some(event) = event_of(&frame) else { continue };
                    deadline.get_or_insert_with(|| Instant::now() + self.cfg.flush_interval);
                    pending.push(event);
                    if pending.len() >= self.cfg.flush_batch {
                        deadline = None;
                        self.flush(&mut pending, &mut opened).await;
                    }
                }
                () = due(deadline) => {
                    deadline = None;
                    self.flush(&mut pending, &mut opened).await;
                }
            }
        }
    }

    async fn flush(&self, pending: &mut Vec<Event>, opened: &mut bool) {
        let Some(last) = pending.last().map(|event| event.seq) else {
            return;
        };
        let content = pending.iter().any(|event| is_content_kind(&event.kind));
        let first_content = content && !*opened;
        match self
            .store
            .append_events(self.team, &self.id, pending, first_content)
            .await
        {
            Ok(written) => {
                *opened |= content;
                if written > 0 {
                    self.wake.publish(&self.id, last).await;
                }
            }
            Err(error) => tracing::warn!(
                event = "background_events_lost",
                response = %self.id,
                lost = pending.len(),
                %error
            ),
        }
        pending.clear();
    }
}

impl ResponsesService {
    /// The recorder of the events of the execution of `id`.
    pub fn recorder(&self, team: TeamId, id: ResponseId) -> EventRecorder {
        EventRecorder {
            store: Arc::clone(&self.store),
            wake: Arc::clone(&self.wake),
            cfg: self.cfg.background,
            team,
            id,
        }
    }

    /// Records a cancel request on `id` and stops its execution when this instance runs it;
    /// false when the response is not generating.
    pub async fn request_cancel(&self, id: &ResponseId) -> Result<bool, ResponseStoreError> {
        let recorded = self.store.request_cancel(id).await?;
        if recorded {
            self.registry.cancel(id);
        }
        Ok(recorded)
    }

    /// The events of `id` after `after` as SSE frames: what is persisted, then what follows, until
    /// the resource ends; an ended resource replays from its row.
    pub fn follow(&self, team: TeamId, id: ResponseId, after: Option<u64>) -> ClientStream {
        let follower = Follower {
            store: Arc::clone(&self.store),
            wake: Arc::clone(&self.wake),
            cfg: self.cfg.background,
            team,
            id,
            cursor: after,
            wakes: Wakes::Unsubscribed,
            ready: VecDeque::new(),
            done: false,
        };
        stream::unfold(follower, |mut follower| async move {
            let frame = follower.next_frame().await?;
            Some((frame, follower))
        })
        .boxed()
    }
}

enum Wakes {
    Unsubscribed,
    Open(BoxStream<'static, u64>),
    Closed,
}

struct Follower {
    store: Arc<dyn ResponseStore>,
    wake: Arc<dyn EventWake>,
    cfg: BackgroundConfig,
    team: TeamId,
    id: ResponseId,
    cursor: Option<u64>,
    wakes: Wakes,
    ready: VecDeque<Bytes>,
    done: bool,
}

impl Follower {
    async fn next_frame(&mut self) -> Option<Bytes> {
        loop {
            if let Some(frame) = self.ready.pop_front() {
                return Some(frame);
            }
            if self.done {
                return None;
            }
            self.refill().await;
        }
    }

    fn queue(&mut self, events: Vec<Event>) {
        for event in events {
            self.cursor = Some(event.seq);
            self.ready.extend(frame_of(&event));
        }
    }

    async fn refill(&mut self) {
        if matches!(self.wakes, Wakes::Unsubscribed) {
            self.wakes = Wakes::Open(self.wake.subscribe(&self.id).await);
        }
        match self
            .store
            .events_after(self.team, &self.id, self.cursor, self.cfg.page)
            .await
        {
            Ok(events) if !events.is_empty() => return self.queue(events),
            Ok(_) => {}
            Err(error) => return self.fail(&error),
        }
        match self.store.get(&self.id).await {
            Ok(Some(row)) if is_generating(row.status) => self.wait().await,
            Ok(Some(row)) => self.replay(&row).await,
            Ok(None) => self.done = true,
            Err(error) => self.fail(&error),
        }
    }

    fn fail(&mut self, error: &ResponseStoreError) {
        tracing::warn!(event = "background_follow_failed", response = %self.id, %error);
        self.done = true;
    }

    async fn wait(&mut self) {
        let poll = tokio::time::sleep(self.cfg.poll_interval);
        let lost = match &mut self.wakes {
            Wakes::Open(wakes) => {
                tokio::select! {
                    woken = wakes.next() => woken.is_none(),
                    () = poll => false,
                }
            }
            Wakes::Unsubscribed | Wakes::Closed => {
                poll.await;
                false
            }
        };
        if lost {
            self.wakes = Wakes::Closed;
        }
    }

    async fn replay(&mut self, row: &ResponseRow) {
        match replay_events(&*self.store, row).await {
            Ok(events) => {
                let after = self.cursor;
                self.queue(
                    events
                        .into_iter()
                        .filter(|event| after.is_none_or(|seen| event.seq > seen))
                        .collect(),
                );
                self.done = true;
            }
            Err(error) => self.fail(&error),
        }
    }
}

/// Every persisted event of `id` after `after`, read page by page.
async fn events_since(
    store: &dyn ResponseStore,
    team: TeamId,
    id: &ResponseId,
    after: Option<u64>,
    page: u32,
) -> Result<Vec<Event>, ResponseStoreError> {
    let mut all: Vec<Event> = Vec::new();
    let mut cursor = after;
    loop {
        let batch = store.events_after(team, id, cursor, page).await?;
        let full = u32::try_from(batch.len()).is_ok_and(|n| n >= page);
        cursor = batch.last().map(|event| event.seq).or(cursor);
        all.extend(batch);
        if !full {
            return Ok(all);
        }
    }
}

/// The status a poll shows on an output item the persisted events have not finished yet.
pub const OPEN_ITEM_GENERATING: &str = "in_progress";
/// The status an output item that was never finished keeps once its resource ended without a
/// settlement.
pub const OPEN_ITEM_CUT: &str = "incomplete";

/// One output item as the persisted events build it, with the last `seq` that touched it.
struct Folding {
    seq: u64,
    item: Value,
}

/// The items in the order the events produced them, and the place of each item still open by its
/// `output_index`.
#[derive(Default)]
struct Fold {
    items: Vec<Folding>,
    open: BTreeMap<usize, usize>,
}

/// The string at `key` of `target`, made one when absent, extended by `delta`.
fn append_text(target: Option<&mut Value>, key: &str, delta: &str) {
    let Some(Value::Object(object)) = target else {
        return;
    };
    let text = object
        .entry(key.to_owned())
        .or_insert_with(|| Value::String(String::new()));
    if let Value::String(text) = text {
        text.push_str(delta);
    }
}

/// The array at `key` of `item`, made one when absent, with `part` appended.
fn push_part(item: &mut Value, key: &str, part: Option<&Value>) {
    let (Some(object), Some(part)) = (item.as_object_mut(), part) else {
        return;
    };
    let parts = object
        .entry(key.to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Value::Array(parts) = parts {
        parts.push(part.clone());
    }
}

fn index_of(data: &Value, key: &str) -> Option<usize> {
    data.get(key)
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
}

/// Applies one persisted event: an `output_item.done` replaces the item open at its index, else it
/// is appended (the finished items keep the order they were finished in); an
/// `output_item.added` opens an item; a delta grows the open item it names; events of other
/// kinds change nothing.
fn fold_event(fold: &mut Fold, event: &Event) {
    let data = &event.data;
    let output_index = index_of(data, "output_index");
    if event.kind == EVENT_OUTPUT_ITEM_DONE {
        let Some(item) = data.get("item").cloned() else {
            return;
        };
        let finished = Folding {
            seq: event.seq,
            item,
        };
        match output_index
            .and_then(|index| fold.open.remove(&index))
            .and_then(|at| fold.items.get_mut(at))
        {
            Some(slot) => *slot = finished,
            None => fold.items.push(finished),
        }
        return;
    }
    let Some(output_index) = output_index else {
        return;
    };
    if event.kind == "response.output_item.added" {
        if let Some(item) = data.get("item").cloned() {
            fold.open.insert(output_index, fold.items.len());
            fold.items.push(Folding {
                seq: event.seq,
                item,
            });
        }
        return;
    }
    let Some(open) = fold
        .open
        .get(&output_index)
        .and_then(|at| fold.items.get_mut(*at))
    else {
        return;
    };
    open.seq = event.seq;
    let delta = data
        .get("delta")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match event.kind.as_str() {
        "response.content_part.added" => push_part(&mut open.item, "content", data.get("part")),
        "response.reasoning_summary_part.added" => {
            push_part(&mut open.item, "summary", data.get("part"));
        }
        "response.output_text.delta" | "response.refusal.delta" => {
            let key = if event.kind == "response.refusal.delta" {
                "refusal"
            } else {
                "text"
            };
            let at = index_of(data, "content_index");
            append_text(part_mut(&mut open.item, "content", at), key, delta);
        }
        "response.reasoning_summary_text.delta" => {
            let at = index_of(data, "summary_index");
            append_text(part_mut(&mut open.item, "summary", at), "text", delta);
        }
        "response.function_call_arguments.delta" => {
            append_text(Some(&mut open.item), "arguments", delta);
        }
        _ => {}
    }
}

/// Part `at` of the array `list` of `item`.
fn part_mut<'a>(item: &'a mut Value, list: &str, at: Option<usize>) -> Option<&'a mut Value> {
    item.get_mut(list)?.get_mut(at?)
}

/// The output items the persisted events built, in output order, each with the last `seq` that
/// touched it (user ruling 2026-12-04): a finished item as its `output_item.done` carried it, an
/// item still open from its `output_item.added` grown by the deltas persisted after it, with the
/// status `open_status`.
fn folded_items(events: &[Event], open_status: &str) -> Vec<(u64, Value)> {
    let mut fold = Fold::default();
    for event in events {
        fold_event(&mut fold, event);
    }
    for at in fold.open.values() {
        if let Some(object) = fold
            .items
            .get_mut(*at)
            .and_then(|open| open.item.as_object_mut())
        {
            object.insert("status".to_owned(), json!(open_status));
        }
    }
    fold.items
        .into_iter()
        .map(|folding| (folding.seq, folding.item))
        .collect()
}

/// The partial output of a generating resource: its finished items and its open items with the
/// status `in_progress`, in output order.
pub fn fold_output(events: &[Event]) -> Vec<Value> {
    folded_items(events, OPEN_ITEM_GENERATING)
        .into_iter()
        .map(|(_, item)| item)
        .collect()
}

/// The body a poll of a generating resource returns: the envelope it was queued with, the state it
/// is in, and the partial output the persisted events fold to.
pub async fn generating_body(
    store: &dyn ResponseStore,
    row: &ResponseRow,
    state: ResponseState,
    page: u32,
) -> Result<Value, ResponseStoreError> {
    let team = row.owner.team;
    let sealed = row
        .envelope
        .as_ref()
        .ok_or_else(|| corrupt("a generating response has no envelope"))?;
    let mut body = store.open_envelope(team, &row.id, sealed).await?;
    let events = events_since(store, team, &row.id, None, page).await?;
    let object = body
        .as_object_mut()
        .ok_or_else(|| corrupt("a response envelope is not an object"))?;
    object.insert("id".to_owned(), json!(row.id.to_string()));
    object.insert("object".to_owned(), json!(OBJECT_RESPONSE));
    object.insert("status".to_owned(), json!(state.name()));
    object.insert("output".to_owned(), Value::Array(fold_output(&events)));
    Ok(body)
}

/// The body of a resource in a stored terminal state, as the client saw it, and the sequence
/// numbers its envelope kept.
pub async fn stored_body(
    store: &dyn ResponseStore,
    row: &ResponseRow,
) -> Result<(Value, SeqTable), ResponseStoreError> {
    let team = row.owner.team;
    let sealed = row
        .envelope
        .as_ref()
        .ok_or_else(|| corrupt("a stored terminal response has no envelope"))?;
    let mut body = store.open_envelope(team, &row.id, sealed).await?;
    let output = store.load_items(team, &row.output_items).await?;
    let object = body
        .as_object_mut()
        .ok_or_else(|| corrupt("a stored response envelope is not an object"))?;
    let seqs = object
        .remove(SEQ_KEY)
        .and_then(|raw| serde_json::from_value(raw).ok())
        .unwrap_or_default();
    object.insert("id".to_owned(), json!(row.id.to_string()));
    object.insert("object".to_owned(), json!(OBJECT_RESPONSE));
    object.insert(
        "output".to_owned(),
        serde_json::to_value(&output).map_err(|_| corrupt("the output cannot be encoded"))?,
    );
    Ok((body, seqs))
}

fn closing_kind(state: ResponseState) -> &'static str {
    match state {
        ResponseState::Completed => "response.completed",
        ResponseState::Failed => "response.failed",
        _ => "response.incomplete",
    }
}

/// The events a resource that ended replays: its opening, the output items it finished and the
/// closing event with the final body. Each carries the `sequence_number` the live stream gave
/// it, where the envelope kept one, otherwise the next in line.
pub async fn replay_events(
    store: &dyn ResponseStore,
    row: &ResponseRow,
) -> Result<Vec<Event>, ResponseStoreError> {
    let (body, seqs) = stored_body(store, row).await?;
    let items = body
        .get("output")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut opening = body.clone();
    if let Some(object) = opening.as_object_mut() {
        object.insert("status".to_owned(), json!("in_progress"));
        object.insert("output".to_owned(), json!([]));
    }
    let mut events = vec![Event {
        seq: 0,
        kind: EVENT_CREATED.to_owned(),
        data: json!({ "type": EVENT_CREATED, "sequence_number": 0, "response": opening }),
    }];
    let mut last = 0u64;
    for (index, item) in items.into_iter().enumerate() {
        let seq = seqs
            .items
            .get(index)
            .copied()
            .unwrap_or_else(|| last.saturating_add(1));
        last = seq;
        events.push(Event {
            seq,
            kind: EVENT_OUTPUT_ITEM_DONE.to_owned(),
            data: json!({
                "type": EVENT_OUTPUT_ITEM_DONE,
                "sequence_number": seq,
                "output_index": index,
                "item": item,
            }),
        });
    }
    let kind = closing_kind(row.status);
    let seq = seqs.terminal.unwrap_or_else(|| last.saturating_add(1));
    events.push(Event {
        seq,
        kind: kind.to_owned(),
        data: json!({ "type": kind, "sequence_number": seq, "response": body }),
    });
    Ok(events)
}

/// How a generating resource ends without a settlement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Close {
    /// The executor was lost, or a cancel it never answered.
    Lost(Loss),
    /// The executor was stopped and confirms it: a cancel ends as cancelled, an elapsed shutdown
    /// grace as failed.
    Stopped(Stop),
    /// The execution failed before it could settle a response.
    Failed { code: String, message: String },
}

impl Close {
    fn event(&self) -> ResponseEvent {
        match self {
            Close::Lost(loss) => loss.event(),
            Close::Stopped(Stop::Cancelled) => ResponseEvent::Cancel,
            Close::Stopped(Stop::Shutdown) | Close::Failed { .. } => ResponseEvent::Fail,
        }
    }
}

/// Ends a generating resource that no executor settles: its persisted events fold into the
/// partial output it keeps, and the envelope says why it ended. False when the row moved on
/// meanwhile (the executor settled it, or another sweep ended it).
pub async fn close_generating(
    store: &dyn ResponseStore,
    row: &ResponseRow,
    how: Close,
    page: u32,
) -> Result<bool, ResponseStoreError> {
    let team = row.owner.team;
    let events = events_since(store, team, &row.id, None, page).await?;
    let folded = folded_items(&events, OPEN_ITEM_CUT);
    let seqs = SeqTable {
        items: folded.iter().map(|(seq, _)| *seq).collect(),
        terminal: Some(events.last().map_or(0, |event| event.seq).saturating_add(1)),
    };
    let output = folded
        .into_iter()
        .filter_map(|(_, item)| serde_json::from_value::<Item>(item).ok())
        .collect();
    let mut envelope = match &row.envelope {
        Some(sealed) => store.open_envelope(team, &row.id, sealed).await?,
        None => json!({ "created_at": row.created_at.as_second() }),
    };
    let object = envelope
        .as_object_mut()
        .ok_or_else(|| corrupt("a response envelope is not an object"))?;
    object.remove("output");
    object.insert("id".to_owned(), json!(row.id.to_string()));
    object.insert("object".to_owned(), json!(OBJECT_RESPONSE));
    object.insert(SEQ_KEY.to_owned(), json!(seqs));
    let event = how.event();
    match how {
        Close::Lost(Loss::ExecutorLost) => {
            object.insert("status".to_owned(), json!(ResponseState::Failed.name()));
            object.insert(
                "error".to_owned(),
                json!({
                    "code": GATEWAY_EXECUTION_LOST,
                    "message": "the gateway instance that was generating this response was lost",
                }),
            );
        }
        Close::Lost(Loss::CancellationUnconfirmed) => {
            object.insert("status".to_owned(), json!(ResponseState::Cancelled.name()));
            object.insert(
                "incomplete_details".to_owned(),
                json!({ "reason": CANCELLATION_UNCONFIRMED }),
            );
        }
        Close::Stopped(Stop::Cancelled) => {
            object.insert("status".to_owned(), json!(ResponseState::Cancelled.name()));
        }
        Close::Stopped(Stop::Shutdown) => {
            object.insert("status".to_owned(), json!(ResponseState::Failed.name()));
            object.insert(
                "error".to_owned(),
                json!({
                    "code": GATEWAY_SHUTDOWN,
                    "message": "the gateway shut down before this response was complete",
                }),
            );
        }
        Close::Failed { code, message } => {
            object.insert("status".to_owned(), json!(ResponseState::Failed.name()));
            object.insert(
                "error".to_owned(),
                json!({ "code": code, "message": message }),
            );
        }
    }
    store
        .end_generation(
            team,
            &row.id,
            Ending {
                event,
                expected_version: Some(row.version),
                output,
                envelope,
            },
        )
        .await
}

/// The `sequence_number` the events of one execution are stamped with: dense from zero across
/// attempts and continuations, remembering which ones finished an output item and closed the
/// response, for the table the envelope keeps.
#[derive(Debug, Default)]
pub struct SeqCounter {
    next: std::sync::atomic::AtomicU64,
    items: Mutex<Vec<u64>>,
    terminal: OnceLock<u64>,
}

impl SeqCounter {
    /// The number of the next event, which is of type `kind`.
    pub fn stamp(&self, kind: &str) -> u64 {
        let seq = self.next.fetch_add(1, Ordering::SeqCst);
        match kind {
            EVENT_OUTPUT_ITEM_DONE => self
                .items
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(seq),
            "response.completed" | "response.incomplete" | "response.failed" => {
                self.terminal.get_or_init(|| seq);
            }
            _ => {}
        }
        seq
    }

    /// The table of what was stamped; a response that was cut closes at the next number.
    pub fn table(&self) -> SeqTable {
        SeqTable {
            items: self
                .items
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
            terminal: Some(
                self.terminal
                    .get()
                    .copied()
                    .unwrap_or_else(|| self.next.load(Ordering::SeqCst)),
            ),
        }
    }
}

/// What a call that runs in the background carries besides the stored resource: its place in the
/// registry (held until the execution ends), the numbering of its events and the `queued` row the
/// admission transaction writes.
#[derive(Clone)]
pub struct BackgroundRun {
    pub registration: Arc<Registration>,
    pub seq: Arc<SeqCounter>,
    pub queued: Arc<NewResponseRow>,
}

impl ResponsesService {
    /// Records the cancel request for `row` and waits up to `cancel_wait` for the executor to end
    /// it, so that the answer shows the state the cancellation led to when it was prompt.
    pub async fn cancel_and_wait(
        &self,
        id: &ResponseId,
    ) -> Result<Option<ResponseRow>, ResponseStoreError> {
        self.request_cancel(id).await?;
        let deadline = Instant::now() + self.cfg.background.cancel_wait;
        loop {
            let row = self.store.get(id).await?;
            let ended = row.as_ref().is_none_or(|row| !is_generating(row.status));
            if ended || Instant::now() >= deadline {
                return Ok(row);
            }
            tokio::time::sleep(CANCEL_POLL).await;
        }
    }
}

const CANCEL_POLL: Duration = Duration::from_millis(50);
