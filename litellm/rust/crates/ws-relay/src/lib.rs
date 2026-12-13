//! Relays one WebSocket session between a client and a provider for any client protocol

mod client;
mod notice;
mod peer;
mod protocol;
mod relay;
mod websocket;

pub use client::WebSocketClient;
pub use peer::{
    ClientSocket, Close, FrameGate, Gated, Provider, ProviderSocket, Received, Ungated,
};
pub use protocol::{Connect, ErrorKind, Observed, OpenFailure, Protocol, Relayed};
pub use relay::relay;
pub use websocket::{WebSocket, WebSocketProvider, WebSocketTarget};
