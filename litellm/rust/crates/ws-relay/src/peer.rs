//! The two sockets a relay joins, and the check every client frame passes on its way to the provider

use std::convert::Infallible;

use litellm_inference::Error;

/// A close frame for the client
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Close {
    pub code: u16,
    pub reason: String,
}

/// The client side of a session. Both directions run at once, so every method takes `&self`
pub trait ClientSocket: Sync {
    type Error: std::error::Error + Send + Sync + 'static;

    /// The client's next frame, or `None` once the client is gone
    fn recv(&self) -> impl Future<Output = Result<Option<String>, Self::Error>> + Send;

    /// Delivers a frame. An error means the client can no longer be reached
    fn send(&self, frame: String) -> impl Future<Output = Result<(), Self::Error>> + Send;

    fn close(&self, close: Close) -> impl Future<Output = Result<(), Self::Error>> + Send;
}

/// The check each client frame passes before it reaches the provider, the start frame included
pub trait FrameGate: Sync {
    type Error: std::error::Error + Send + Sync + 'static;

    fn gate(&self, frame: String) -> impl Future<Output = Result<Gated, Self::Error>> + Send;
}

/// A client frame as the provider should get it, or why it is not relayed
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gated {
    Relay(String),
    Deny(String),
}

/// Relays every client frame unchanged
pub struct Ungated;

impl FrameGate for Ungated {
    type Error = Infallible;

    async fn gate(&self, frame: String) -> Result<Gated, Infallible> {
        Ok(Gated::Relay(frame))
    }
}

/// Opens the provider side of a session at a target the protocol names. A provider whose wire differs from the
/// client's translates in its socket, both ways, so the relay only ever carries the client's protocol
pub trait Provider: Sync {
    type Target: Sync;
    type Socket: ProviderSocket;

    /// A refusal carries the provider's HTTP status as an upstream response
    fn connect(
        &self,
        target: &Self::Target,
    ) -> impl Future<Output = Result<Self::Socket, Error>> + Send;
}

/// One open provider session. Both directions run at once, so every method takes `&self`
pub trait ProviderSocket: Sync {
    fn send(&self, frame: String) -> impl Future<Output = Result<(), Error>> + Send;

    /// What the provider sent next. An error is a frame the relay cannot read
    fn recv(&self) -> impl Future<Output = Result<Received, Error>> + Send;

    fn close(&self) -> impl Future<Output = ()> + Send;
}

/// What the provider side gave the relay next
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Received {
    Frame(String),
    /// The provider closed the session with a close frame
    Closed(Close),
    /// The connection ended without a close frame
    Dropped(String),
}
