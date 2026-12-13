//! What a relay asks of the protocol it carries: how a session opens, what the provider's frames mean, how a session
//! the client leaves ends, how a failure reads to the client, and what the session reports

use std::time::Duration;

use litellm_inference::Error;

/// Where the provider side opens, and the frame that starts the session there, if the session needs one
pub struct Connect<T> {
    pub target: T,
    /// Passes the frame gate before the provider is contacted. `None` joins a session already running upstream
    pub start: Option<String>,
}

/// What kept a session from opening. Only the client notice carries diagnostic text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenFailure {
    Preparation,
    GateDenied,
    GateError,
    Refused {
        status: u16,
    },
    ConnectTimeout,
    Connect,
    /// The provider socket opened, but delivery of the start frame is uncertain.
    StartWrite,
}

/// What a provider frame means to the session
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Observed {
    Ongoing,
    /// The provider ended the session. The relay delivers the frame, then keeps relaying and observing until the
    /// provider closes or the close deadline passes, so a final report is not lost
    Ended,
}

/// How a connected session went, as the relay saw it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Relayed {
    /// From the start of `relay` to the end of the session
    pub elapsed: Duration,
    /// The provider closed with another code than 1000 or dropped the connection, or relaying failed
    pub abnormal: bool,
}

/// What an error event tells the client
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The gate denied the client's frame
    InvalidRequest,
    /// The session failed on the server's side
    Server,
}

/// The rules of one client protocol. The relay owns the sockets, the gate, the close deadline and the close codes,
/// and asks the protocol everything that depends on what the frames mean. Only frames the protocol reads are decoded:
/// every relayed frame stays the text its sender wrote
pub trait Protocol {
    type Target: Sync;
    /// What the protocol keeps from the provider's frames while the session runs
    type Meter: Default;
    type Outcome;

    /// An error is reported to the client as a server failure, and the provider is never contacted
    fn connect(&self) -> Result<Connect<Self::Target>, Error>;

    /// Sees each provider frame before it reaches the client, in order
    fn observe(&self, meter: &mut Self::Meter, frame: &str) -> Observed;

    /// Whether this client frame ends the session gracefully
    fn closes(&self, client_frame: &str) -> bool;

    /// What the relay sends the provider for a client that leaves without ending the session itself. `None` leaves
    /// the session running upstream
    fn close_frame(&self) -> Option<String>;

    /// The error event a client is sent before its session fails or a frame of its is denied
    fn error_event(&self, message: &str, kind: ErrorKind) -> String;

    /// The session failed to open. The relay has already notified the client.
    fn not_connected(self, cause: OpenFailure) -> Self::Outcome;

    fn connected(self, meter: Self::Meter, relayed: Relayed) -> Self::Outcome;
}
