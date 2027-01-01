use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::watch,
    task::JoinHandle,
};

use crate::{Error, ports::HOST};

/// A TCP proxy in front of one Redis port, for outages a container cannot stage on one socket.
pub struct TcpProxy {
    port: u16,
    cuts: Arc<watch::Sender<u64>>,
    mutes: Arc<watch::Sender<u64>>,
    closes: Arc<watch::Sender<u64>>,
    silent: Arc<AtomicBool>,
    accepting: JoinHandle<()>,
}

impl TcpProxy {
    pub async fn start(upstream: u16) -> Result<Self, Error> {
        let listener = TcpListener::bind((HOST, 0)).await.map_err(Error::Port)?;
        let port = listener.local_addr().map_err(Error::Port)?.port();
        let cuts = Arc::new(watch::Sender::new(0));
        let mutes = Arc::new(watch::Sender::new(0));
        let closes = Arc::new(watch::Sender::new(0));
        let silent = Arc::new(AtomicBool::new(false));
        let accepting = litellm_call_scope::spawn_detached(accept(
            listener,
            upstream,
            cuts.clone(),
            Faults {
                mutes: mutes.clone(),
                closes: closes.clone(),
                silent: silent.clone(),
            },
        ));
        Ok(Self {
            port,
            cuts,
            mutes,
            closes,
            silent,
            accepting,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// Stops forwarding on every connection open now while keeping both its sockets open, the way
    /// a half-open TCP connection looks to the client: writes succeed and no reply ever comes.
    /// Connections opened afterwards forward normally.
    pub fn blackhole_open_connections(&self) {
        self.cuts.send_modify(|cut| *cut += 1);
    }

    /// Keeps passing every connection open now on to Redis but drops Redis's replies, so Redis runs
    /// each command and the client times out waiting for it. Connections opened afterwards forward
    /// normally.
    pub fn drop_replies_on_open_connections(&self) {
        self.mutes.send_modify(|mute| *mute += 1);
    }

    /// `drop_replies_on_open_connections`, and for every connection opened afterwards too.
    pub fn drop_every_reply(&self) {
        self.silent.store(true, Ordering::SeqCst);
        self.drop_replies_on_open_connections();
    }

    /// Closes every connection open now once Redis answers its next command, dropping that answer,
    /// so Redis runs the command and the client sees the connection drop instead of a reply.
    pub fn close_open_connections_after_their_next_reply(&self) {
        self.closes.send_modify(|close| *close += 1);
    }
}

struct Faults {
    mutes: Arc<watch::Sender<u64>>,
    closes: Arc<watch::Sender<u64>>,
    silent: Arc<AtomicBool>,
}

impl Drop for TcpProxy {
    fn drop(&mut self) {
        self.accepting.abort();
    }
}

async fn accept(
    listener: TcpListener,
    upstream: u16,
    cuts: Arc<watch::Sender<u64>>,
    faults: Faults,
) {
    while let Ok((client, _)) = listener.accept().await {
        litellm_call_scope::spawn_detached(forward(
            client,
            upstream,
            cuts.subscribe(),
            Subscribed {
                mute: faults.mutes.subscribe(),
                close: faults.closes.subscribe(),
                silent: faults.silent.load(Ordering::SeqCst),
            },
        ));
    }
}

struct Subscribed {
    mute: watch::Receiver<u64>,
    close: watch::Receiver<u64>,
    silent: bool,
}

async fn forward(
    client: TcpStream,
    upstream: u16,
    mut cut: watch::Receiver<u64>,
    Subscribed {
        mut mute,
        mut close,
        silent,
    }: Subscribed,
) {
    let Ok(server) = TcpStream::connect((HOST, upstream)).await else {
        return;
    };
    let (mut client_reads, mut client_writes) = client.into_split();
    let (mut server_reads, mut server_writes) = server.into_split();
    let requests = async {
        let _ = tokio::io::copy(&mut client_reads, &mut server_writes).await;
        let _ = server_writes.shutdown().await;
    };
    let replies = async {
        if silent {
            let _ = tokio::io::copy(&mut server_reads, &mut tokio::io::sink()).await;
            return;
        }
        tokio::select! {
            _ = tokio::io::copy(&mut server_reads, &mut client_writes) => {
                let _ = client_writes.shutdown().await;
            }
            Ok(()) = mute.changed() => {
                let _ = tokio::io::copy(&mut server_reads, &mut tokio::io::sink()).await;
            }
            Ok(()) = close.changed() => {
                let _ = server_reads.read(&mut [0; 4096]).await;
                let _ = client_writes.shutdown().await;
            }
        }
    };
    tokio::select! {
        _ = async { tokio::join!(requests, replies) } => {}
        _ = cut.changed() => {
            while cut.changed().await.is_ok() {}
        }
    }
}
