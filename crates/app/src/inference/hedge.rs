//! Hedged execution (`fastest_response`, design §8.3, D39): up to `max_parallel` attempts of one
//! group run at once, each started `hedge_delay_ms` after the previous one. The first attempt to
//! pass its commit point is served and every other one is cancelled and settled before the call
//! goes on, so that nothing of a loser stays reserved, in flight or open towards the client.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use futures_util::stream::FuturesUnordered;
use futures_util::{FutureExt, StreamExt};
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::commit::AttemptState;
use litellm_domain::router::policy::Hedge;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::CallEndpoint;
use super::attempt::{AttemptEnd, DriveState, Served, Stop, attempt_span};
use super::pipeline::{CallPipeline, Frozen};
use crate::admission::Ticket;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::RouteDecision;

/// An attempt that is routed and admitted and waits to run.
pub(super) struct Launch {
    pub(super) decision: RouteDecision,
    pub(super) ticket: Ticket,
    pub(super) attempt: u16,
}

/// What a round waits for: an attempt that ended, or the next attempt being made ready.
enum Event<E: CallEndpoint> {
    Finished(usize, Result<AttemptEnd<E>, AppError>),
    Next(Option<Box<Launch>>),
}

/// What routing and admitting the next attempt works on, one preparation at a time.
type Shared<'a> = Mutex<(&'a mut DriveState, &'a mut BTreeSet<DeploymentId>)>;

/// What stays the same through a round.
struct Ctx<'a, E: CallEndpoint> {
    f: &'a Frozen<E>,
    target: &'a ResolvedModel,
    path: &'a [ModelGroupId],
    shared: &'a Shared<'a>,
    max: usize,
    delay: Duration,
    /// Cancelled by a blocking `during_call` plugin: the upstream of every attempt in flight.
    plugin_stop: CancellationToken,
}

/// The attempts of a round and how each stands.
struct Round<'a, E: CallEndpoint> {
    running: FuturesUnordered<BoxFuture<'a, Event<E>>>,
    tokens: Vec<CancellationToken>,
    states: Vec<AttemptState>,
    live: usize,
    /// Cancelled once no further attempt may start (a winner, or no attempt left in flight).
    closing: CancellationToken,
    result: Result<AttemptEnd<E>, AppError>,
    ended_for_good: bool,
}

impl<E: CallEndpoint> Round<'_, E> {
    fn mark(&mut self, index: usize, state: AttemptState) {
        self.states
            .get_mut(index)
            .into_iter()
            .for_each(|slot| *slot = state);
    }

    /// Takes in an ended attempt; the attempt that committed is returned.
    fn finished(
        &mut self,
        index: usize,
        ended: Result<AttemptEnd<E>, AppError>,
    ) -> Option<Served<E>> {
        self.live = self.live.saturating_sub(1);
        match ended {
            Ok(AttemptEnd::Served(served)) => {
                self.mark(index, AttemptState::Committed { order: 0 });
                return Some(served);
            }
            Ok(failed @ AttemptEnd::Failed { .. }) => {
                self.mark(index, AttemptState::Failed);
                if !self.ended_for_good {
                    self.result = Ok(failed);
                }
            }
            Err(error) => {
                self.mark(index, AttemptState::Failed);
                if !self.ended_for_good {
                    self.result = Err(error);
                    self.ended_for_good = true;
                }
            }
        }
        None
    }

    /// Cancels the attempts `Hedge` names as losing next to the winner.
    fn cancel_losers(&self) {
        let losers = Hedge::losers_to_cancel(&self.states);
        self.tokens
            .iter()
            .enumerate()
            .filter(|(index, _)| losers.contains(index))
            .for_each(|(_, token)| token.cancel());
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Runs one round of hedged attempts of `target`, `first` being the attempt already routed
    /// and admitted. Returns the attempt that committed first; when none did, the failure of the
    /// last attempt that failed (every deployment tried is left in `excluded`), or the error that
    /// ended an attempt for good. A loser is cancelled through its own token and awaited, and a
    /// token that is already cancelled wins the race against anything the loser had ready, so
    /// a loser never comes back open. The next attempt is made ready next to the running ones,
    /// not in their way.
    pub(super) async fn run_hedged(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        st: &mut DriveState,
        excluded: &mut BTreeSet<DeploymentId>,
        hedge: Hedge,
        first: Launch,
    ) -> Result<AttemptEnd<E>, AppError> {
        let path = st.path.clone();
        let shared = Mutex::new((st, excluded));
        let ctx = Ctx {
            f,
            target,
            path: &path,
            shared: &shared,
            max: usize::try_from(hedge.max_parallel).unwrap_or(usize::MAX),
            delay: Duration::from_millis(hedge.hedge_delay_ms),
            plugin_stop: CancellationToken::new(),
        };
        let mut round = Round {
            running: FuturesUnordered::new(),
            tokens: Vec::new(),
            states: Vec::new(),
            live: 0,
            closing: CancellationToken::new(),
            result: Err(AppError::Internal("no hedged attempt ran")),
            ended_for_good: false,
        };
        self.start(&mut round, &ctx, first).await;
        let won = self.await_winner(&mut round, &ctx).await;
        round.closing.cancel();
        let Some(won) = won else {
            return round.result;
        };
        round.cancel_losers();
        while let Some(event) = round.running.next().await {
            self.release(event).await;
        }
        Ok(AttemptEnd::Served(won))
    }

    /// Takes events until an attempt commits or nothing is left to wait for.
    async fn await_winner<'a>(
        &'a self,
        round: &mut Round<'a, E>,
        ctx: &'a Ctx<'a, E>,
    ) -> Option<Served<E>> {
        while let Some(event) = round.running.next().await {
            match event {
                Event::Finished(index, ended) => {
                    if let Some(won) = round.finished(index, ended) {
                        return Some(won);
                    }
                    if round.live == 0 {
                        round.closing.cancel();
                    }
                }
                Event::Next(Some(launch)) if !round.closing.is_cancelled() => {
                    self.start(round, ctx, *launch).await;
                }
                other => self.release(other).await,
            }
        }
        None
    }

    /// Gives up the attempt an event holds that never ran: its reservation is abandoned.
    async fn release(&self, event: Event<E>) {
        if let Event::Next(Some(launch)) = event {
            self.svc.admission.abandon(launch.ticket).await;
        }
    }

    /// Runs `launch` as the next attempt of the round and, while the round may still grow,
    /// starts making the one after it ready.
    async fn start<'a>(&'a self, round: &mut Round<'a, E>, ctx: &'a Ctx<'a, E>, launch: Launch) {
        let index = round.tokens.len();
        let token = ctx.f.cancel.child_token();
        round.tokens.push(token.clone());
        round.states.push(AttemptState::Buffering);
        round.live += 1;
        ctx.shared
            .lock()
            .await
            .1
            .insert(launch.decision.deployment.id);
        let stop = (token, ctx.plugin_stop.clone());
        round.running.push(
            self.hedged_attempt(ctx.f, ctx.target, ctx.path, index, stop, launch)
                .map(|(index, ended)| Event::Finished(index, ended))
                .boxed(),
        );
        if round.tokens.len() < ctx.max {
            round.running.push(
                self.next_launch(ctx, round.closing.clone())
                    .map(|next| Event::Next(next.map(Box::new)))
                    .boxed(),
            );
        }
    }

    /// One attempt of the round. `stop` holds its own stop token and the round's plugin token: a
    /// blocking `during_call` plugin that rejects cancels the latter, and with it the upstream
    /// of every attempt in flight.
    async fn hedged_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        path: &[ModelGroupId],
        index: usize,
        (token, plugin_stop): (CancellationToken, CancellationToken),
        launch: Launch,
    ) -> (usize, Result<AttemptEnd<E>, AppError>) {
        let Launch {
            decision,
            ticket,
            attempt,
        } = launch;
        let stop = Stop {
            token: &token,
            abort_open: true,
            upstream: Some(&plugin_stop),
        };
        let ended = self
            .run_attempt(
                f,
                target,
                decision,
                ticket,
                attempt,
                path,
                path.len() > 1,
                None,
                stop,
            )
            .instrument(attempt_span(attempt))
            .await;
        (index, ended)
    }

    /// The next hedged attempt, after the hedge delay: routed to a deployment not tried yet and
    /// admitted on its own. A round that is closing, a client that left, a spent request budget,
    /// no deployment left or an admission that refuses (budget, rate limit) means no further
    /// attempt, not a failed call.
    async fn next_launch(&self, ctx: &Ctx<'_, E>, closing: CancellationToken) -> Option<Launch> {
        tokio::select! {
            biased;
            () = closing.cancelled() => return None,
            () = tokio::time::sleep(ctx.delay) => {}
        }
        if Instant::now() >= ctx.f.deadline || ctx.f.cancel.is_cancelled() {
            return None;
        }
        let mut guard = ctx.shared.lock().await;
        let (st, excluded) = &mut *guard;
        let decision = match self.route_open(ctx.f, ctx.target, st, excluded, None).await {
            Ok(decision) => decision,
            Err(error) => {
                tracing::debug!(event = "hedge_attempt_not_routed", ?error);
                return None;
            }
        };
        match self.ticket_for(ctx.f, ctx.target, &decision, st).await {
            Ok((ticket, attempt)) => Some(Launch {
                decision,
                ticket,
                attempt,
            }),
            Err(error) => {
                tracing::debug!(event = "hedge_attempt_not_admitted", %error);
                None
            }
        }
    }
}
