//! Continuing a stream that broke after the client had seen plain text (§8.3, D46): the rules
//! that decide whether it may go on at another deployment, and how the text already written is
//! handed over as an assistant prefill and joined to the new stream. Only text and facts about
//! the stream are handled here; the wire shapes belong to the call pipeline.

use super::error_class::UpstreamErrorClass;

/// What the client has been sent of the answer so far.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Emitted {
    pub text: String,
    /// The tokens `text` is counted as.
    pub output_tokens: u64,
    /// Something other than plain answer text was written (a tool call, reasoning, audio, ...).
    pub disqualified: bool,
}

/// Whatever else a delta carried besides answer text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeltaFacts {
    pub tool_call: bool,
    pub reasoning: bool,
    pub audio: bool,
    pub image: bool,
    pub annotation: bool,
    pub refusal: bool,
    /// A content block of a kind this gateway does not read.
    pub other_block: bool,
    /// The answer was closed (a finish reason, a stop reason): nothing is left to continue.
    pub finished: bool,
}

/// Content that cannot be handed back as a text prefill.
pub fn disqualifying(delta: &DeltaFacts) -> bool {
    delta.tool_call
        || delta.reasoning
        || delta.audio
        || delta.image
        || delta.annotation
        || delta.refusal
        || delta.other_block
        || delta.finished
}

/// How many times one stream may be continued; each continuation is another attempt at the
/// upstream, and a stream cut again and again is not worth following.
pub const MAX_CONTINUATIONS: u8 = 2;

/// The facts of the call a continuation is judged on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationContext {
    /// The group's `mid_stream_continuation`.
    pub enabled: bool,
    /// The continuations this stream has had already.
    pub continuations: u8,
    pub error_class: UpstreamErrorClass,
    /// The request shapes its output: several choices, structured output, a forced tool, merged
    /// reasoning.
    pub constrained: bool,
    /// A blocking `post_call` or full-response plugin needs the whole answer from one stream.
    pub blocking_post_call: bool,
    /// The tightened output cap less what was written; `None` when nothing is left.
    pub remaining_output_cap: Option<u64>,
}

/// Why a stream is not continued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotContinued {
    pub reason: &'static str,
}

/// Whether a stream cut after `e` may be continued; the first rule that fails says why not.
pub fn eligible(e: &Emitted, cx: &ContinuationContext) -> Result<(), NotContinued> {
    let refuse = |reason| Err(NotContinued { reason });
    if !cx.enabled {
        return refuse("disabled");
    }
    if cx.continuations >= MAX_CONTINUATIONS {
        return refuse("continuation_limit");
    }
    if e.text.is_empty() {
        return refuse("nothing_emitted");
    }
    if e.disqualified {
        return refuse("disqualifying_content");
    }
    if !continuable_class(cx.error_class) {
        return refuse("error_class");
    }
    if cx.constrained {
        return refuse("constrained_output");
    }
    if cx.blocking_post_call {
        return refuse("blocking_post_call");
    }
    if cx.remaining_output_cap.is_none() {
        return refuse("no_output_left");
    }
    Ok(())
}

/// Failures of the upstream's capacity or transport; a refusal of the content itself would be
/// repeated by any other deployment (`ContentPolicy`), and the rest are not about this stream.
fn continuable_class(class: UpstreamErrorClass) -> bool {
    match class {
        UpstreamErrorClass::RateLimited
        | UpstreamErrorClass::Overloaded
        | UpstreamErrorClass::Server
        | UpstreamErrorClass::Timeout
        | UpstreamErrorClass::Connection => true,
        UpstreamErrorClass::Auth
        | UpstreamErrorClass::PaymentRequired
        | UpstreamErrorClass::NotFound
        | UpstreamErrorClass::ContextWindow
        | UpstreamErrorClass::ContentPolicy
        | UpstreamErrorClass::BadRequest => false,
    }
}

/// The output cap less the tokens already written; `None` when none is left.
pub fn reduced_cap(cap: u64, emitted_tokens: u64) -> Option<u64> {
    cap.checked_sub(emitted_tokens).filter(|left| *left > 0)
}

/// The last turn of the request being continued.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LastTurn {
    pub assistant: bool,
    /// The turn is a prefill (`prefix: true` on chat, any trailing assistant turn on messages).
    pub prefix: bool,
    /// The turn's text, when it is plain text.
    pub text: Option<String>,
}

/// How the written text joins the request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefillPlan {
    /// A new assistant prefill turn after the request's turns.
    Append,
    /// The request already ends in a prefill turn: this is its text, with the written text added.
    ExtendTrailingPrefix(String),
}

/// `None` when the request ends in an assistant turn that is not a prefill, or in a prefill whose
/// text cannot be read: the answer it asks for is not the one that was cut.
pub fn prefill_plan(last: Option<&LastTurn>, emitted: &str) -> Option<PrefillPlan> {
    let Some(last) = last.filter(|turn| turn.assistant) else {
        return Some(PrefillPlan::Append);
    };
    if !last.prefix {
        return None;
    }
    last.text
        .as_ref()
        .map(|text| PrefillPlan::ExtendTrailingPrefix(format!("{text}{emitted}")))
}

/// The whitespace that ends `prefill`; some upstreams strip it from a prefill and write it again.
pub fn resendable_whitespace(prefill: &str) -> &str {
    prefill.strip_prefix(prefill.trim_end()).unwrap_or_default()
}

/// What a continuation that has produced `generated` so far adds to the client's stream: the
/// part after an echo of the prefill (some upstreams repeat it) and after the trailing whitespace
/// they write again. `None` while `generated` is still no more than the start of such an echo.
pub fn continued_text(prefill: &str, generated: &str) -> Option<String> {
    if let Some(rest) = generated.strip_prefix(prefill) {
        return Some(rest.to_owned());
    }
    let whitespace = resendable_whitespace(prefill);
    if prefill.starts_with(generated) || whitespace.starts_with(generated) {
        return None;
    }
    Some(
        generated
            .strip_prefix(whitespace)
            .unwrap_or(generated)
            .to_owned(),
    )
}
