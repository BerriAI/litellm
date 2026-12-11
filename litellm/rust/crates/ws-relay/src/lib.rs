//! Relays one WebSocket session between a client and a provider for any client protocol

mod notice;
mod peer;
mod protocol;
mod relay;
mod websocket;

pub use peer::{
    ClientSocket, Close, FrameGate, Gated, Provider, ProviderSocket, Received, Ungated,
};
pub use protocol::{Connect, ErrorKind, Observed, Protocol, Relayed};
pub use relay::relay;
pub use websocket::{WebSocket, WebSocketProvider, WebSocketTarget};
