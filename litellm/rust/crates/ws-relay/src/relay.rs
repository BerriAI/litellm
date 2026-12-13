//! The relay: opens the provider's side, carries frames both ways until either side ends the session, then lets the
//! provider finish within the close deadline so its final report is observed

use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use litellm_error::Report;
use litellm_inference::Error;
use tokio::time::{Instant, timeout_at};
use tokio_util::sync::CancellationToken;

use crate::{
    notice,
    peer::{ClientSocket, Close, FrameGate, Gated, Provider, ProviderSocket, Received},
    protocol::{Connect, ErrorKind, Observed, OpenFailure, Protocol, Relayed},
};

/// Why relaying stopped before the session ended on its own
enum Failure<C, G> {
    Client(C),
    Gate(G),
    /// The provider's socket failed, or sent a frame that is not text
    Upstream(Error),
    /// Sending to the provider failed, which only matters when the provider did not end the session itself
    UpstreamSend(Error),
}

impl<C: std::error::Error + 'static, G: std::error::Error + 'static> Failure<C, G> {
    fn message(&self) -> String {
        match self {
            Self::Client(error) => Report::new(error).to_string(),
            Self::Gate(error) => Report::new(error).to_string(),
            Self::Upstream(error) | Self::UpstreamSend(error) => Report::new(error).to_string(),
        }
    }
}

/// Relays one session and answers what the protocol makes of it. Every failure is reported to the client before
/// this returns
#[tracing::instrument(name = "litellm.ws_relay", level = "debug", skip_all, fields(outcome))]
pub async fn relay<R, P, C, G>(
    protocol: R,
    provider: &P,
    client: &C,
    gate: &G,
    close_deadline: Duration,
) -> R::Outcome
where
    R: Protocol,
    P: Provider<Target = R::Target>,
    C: ClientSocket,
    G: FrameGate,
{
    let started = Instant::now();
    let opened = match open(&protocol, provider, gate).await {
        Ok(opened) => opened,
        Err((cause, failed)) => {
            fail(&protocol, client, &failed).await;
            tracing::Span::current().record("outcome", "not_connected");
            return protocol.not_connected(cause);
        }
    };
    let mut meter = R::Meter::default();
    let abnormal = AtomicBool::new(false);
    let result = forward(
        opened,
        &protocol,
        &mut meter,
        client,
        gate,
        &abnormal,
        close_deadline,
    )
    .await;
    let elapsed = started.elapsed();
    if let Err(failure) = &result {
        let message = notice::scrubbed(&failure.message());
        tracing::warn!(error = %message, "Session relay failed");
        fail(&protocol, client, &Failed::Relay(message)).await;
    }
    tracing::Span::current().record("outcome", if result.is_err() { "failed" } else { "ended" });
    protocol.connected(
        meter,
        Relayed {
            elapsed,
            abnormal: result.is_err() || abnormal.load(Ordering::Relaxed),
        },
    )
}

enum Failed {
    Refused(u16),
    Relay(String),
    NotAllowed,
}

async fn fail<R: Protocol, C: ClientSocket>(protocol: &R, client: &C, failed: &Failed) {
    let (event, close) = match failed {
        Failed::Refused(status) => {
            let (message, close) = notice::handshake_refused(*status);
            (
                Some(protocol.error_event(&message, ErrorKind::Server)),
                close,
            )
        }
        Failed::Relay(message) => (
            Some(protocol.error_event(message, ErrorKind::Server)),
            notice::relay_failed(message),
        ),
        Failed::NotAllowed => (None, notice::session_not_allowed()),
    };
    if let Some(event) = event
        && let Err(error) = client.send(event).await
    {
        tracing::debug!(error = %Report::new(&error), "Client is gone before the failure notice");
    }
    if let Err(error) = client.close(close).await {
        tracing::debug!(error = %Report::new(&error), "Client is already closed");
    }
}

/// Gates the start frame, connects to the provider and sends it
async fn open<R, P, G>(
    protocol: &R,
    provider: &P,
    gate: &G,
) -> Result<P::Socket, (OpenFailure, Failed)>
where
    R: Protocol,
    P: Provider<Target = R::Target>,
    G: FrameGate,
{
    let Connect { target, start } = protocol
        .connect()
        .map_err(|error| open_failure(OpenFailure::Preparation, &error))?;
    let start = match start {
        Some(frame) => match gate.gate(frame).await {
            Ok(Gated::Relay(frame)) => Some(frame),
            Ok(Gated::Deny(_)) => return Err((OpenFailure::GateDenied, Failed::NotAllowed)),
            Err(error) => return Err(open_failure(OpenFailure::GateError, &error)),
        },
        None => None,
    };
    let socket =
        provider
            .connect(&target)
            .await
            .map_err(|error| match error.upstream_response() {
                Some((status, _)) => (OpenFailure::Refused { status }, Failed::Refused(status)),
                None if error.timeout().is_some() => {
                    open_failure(OpenFailure::ConnectTimeout, &error)
                }
                None => open_failure(OpenFailure::Connect, &error),
            })?;
    if let Some(start) = start {
        socket
            .send(start)
            .await
            .map_err(|error| open_failure(OpenFailure::StartWrite, &error))?;
    }
    Ok(socket)
}

fn open_failure(
    cause: OpenFailure,
    error: &(impl std::error::Error + 'static),
) -> (OpenFailure, Failed) {
    (
        cause,
        Failed::Relay(notice::scrubbed(&Report::new(error).to_string())),
    )
}

async fn forward<R, S, C, G>(
    socket: S,
    protocol: &R,
    meter: &mut R::Meter,
    client: &C,
    gate: &G,
    abnormal: &AtomicBool,
    close_deadline: Duration,
) -> Result<(), Failure<C::Error, G::Error>>
where
    R: Protocol,
    S: ProviderSocket,
    C: ClientSocket,
    G: FrameGate,
{
    let client_gone = CancellationToken::new();
    let close_sent = AtomicBool::new(false);
    let mut from_client = Box::pin(client_frames(
        protocol,
        client,
        gate,
        &socket,
        &close_sent,
        &client_gone,
    ));
    let mut from_provider = Box::pin(provider_frames(
        protocol,
        meter,
        &socket,
        client,
        &client_gone,
        abnormal,
        close_deadline,
    ));
    let client_result = tokio::select! {
        biased;
        provider = &mut from_provider => {
            close_upstream(&socket, Instant::now() + close_deadline).await;
            return provider;
        }
        client = &mut from_client => Some(client),
        () = client_gone.cancelled() => None,
    };
    drop(from_client);
    let deadline = Instant::now() + close_deadline;
    if let Some(close) = protocol.close_frame()
        && !close_sent.load(Ordering::Relaxed)
    {
        let sent = timeout_at(deadline, socket.send(close)).await;
        if !matches!(sent, Ok(Ok(()))) {
            tracing::debug!("Provider did not take the close frame sent for the client");
        }
    }
    let provider = timeout_at(deadline, &mut from_provider).await;
    close_upstream(&socket, deadline).await;
    match (provider, client_result) {
        (Ok(provider), client) => {
            provider?;
            match client {
                Some(Err(Failure::UpstreamSend(_))) | Some(Ok(())) | None => Ok(()),
                Some(Err(failure)) => Err(failure),
            }
        }
        (Err(_), Some(client)) => client,
        (Err(_), None) => Ok(()),
    }
}

async fn close_upstream<S: ProviderSocket>(socket: &S, deadline: Instant) {
    if timeout_at(deadline, socket.close()).await.is_err() {
        tracing::debug!("Provider did not finish closing before the deadline");
    }
}

async fn client_frames<R, S, C, G>(
    protocol: &R,
    client: &C,
    gate: &G,
    socket: &S,
    close_sent: &AtomicBool,
    client_gone: &CancellationToken,
) -> Result<(), Failure<C::Error, G::Error>>
where
    R: Protocol,
    S: ProviderSocket,
    C: ClientSocket,
    G: FrameGate,
{
    loop {
        let Some(frame) = client.recv().await.map_err(Failure::Client)? else {
            client_gone.cancel();
            return Ok(());
        };
        let closes = protocol.closes(&frame);
        let frame = match gate.gate(frame).await.map_err(Failure::Gate)? {
            Gated::Relay(frame) => frame,
            Gated::Deny(message) => {
                client
                    .send(protocol.error_event(&message, ErrorKind::InvalidRequest))
                    .await
                    .map_err(Failure::Client)?;
                continue;
            }
        };
        socket.send(frame).await.map_err(Failure::UpstreamSend)?;
        if closes {
            close_sent.store(true, Ordering::Relaxed);
        }
    }
}

async fn provider_frames<R, S, C, G>(
    protocol: &R,
    meter: &mut R::Meter,
    socket: &S,
    client: &C,
    client_gone: &CancellationToken,
    abnormal: &AtomicBool,
    close_deadline: Duration,
) -> Result<(), Failure<C::Error, G>>
where
    R: Protocol,
    S: ProviderSocket,
    C: ClientSocket,
{
    loop {
        let frame = match socket.recv().await.map_err(Failure::Upstream)? {
            Received::Frame(frame) => frame,
            Received::Closed(close) => {
                if !notice::is_normal(close.code) {
                    abnormal.store(true, Ordering::Relaxed);
                }
                close_client(client, notice::from_provider(close.code, &close.reason)).await;
                return Ok(());
            }
            Received::Dropped(reason) => {
                abnormal.store(true, Ordering::Relaxed);
                close_client(client, notice::from_provider(1006, &reason)).await;
                return Ok(());
            }
        };
        if protocol.observe(meter, &frame) == Observed::Ended {
            return finish(
                protocol,
                meter,
                socket,
                client,
                client_gone,
                frame,
                close_deadline,
            )
            .await;
        }
        if !client_gone.is_cancelled() && client.send(frame).await.is_err() {
            client_gone.cancel();
        }
    }
}

/// After the provider ends the session, keeps relaying until it closes or the deadline passes
async fn finish<R, S, C, G>(
    protocol: &R,
    meter: &mut R::Meter,
    socket: &S,
    client: &C,
    client_gone: &CancellationToken,
    ended_frame: String,
    close_deadline: Duration,
) -> Result<(), Failure<C::Error, G>>
where
    R: Protocol,
    S: ProviderSocket,
    C: ClientSocket,
{
    let deadline = Instant::now() + close_deadline;
    let mut frame = ended_frame;
    loop {
        if !client_gone.is_cancelled()
            && !matches!(timeout_at(deadline, client.send(frame)).await, Ok(Ok(())))
        {
            client_gone.cancel();
        }
        frame = match timeout_at(deadline, socket.recv()).await {
            Err(_) => {
                close_client(client, notice::normal()).await;
                return Ok(());
            }
            Ok(received) => match received.map_err(Failure::Upstream)? {
                Received::Frame(frame) => frame,
                Received::Closed(close) => {
                    close_client(client, notice::from_provider(close.code, &close.reason)).await;
                    return Ok(());
                }
                Received::Dropped(_) => {
                    close_client(client, notice::normal()).await;
                    return Ok(());
                }
            },
        };
        protocol.observe(meter, &frame);
    }
}

async fn close_client<C: ClientSocket>(client: &C, close: Close) {
    if let Err(error) = client.close(close).await {
        tracing::debug!(error = %Report::new(&error), "Client is already closed");
    }
}
