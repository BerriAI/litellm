//! `FaultProxy`: a loopback TCP proxy in front of a real local server that injects
//! connection-level faults only (plan D2). It never writes bytes of its own.

use std::io;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};

use crate::SupportError;

const READ_BUF: usize = 16 * 1024;

/// What the proxy does to each accepted connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// Forwards the response head and its first `k` HTTP/1.1 chunks, then resets the client.
    CutAfterFrames(u32),
    /// Holds the first response bytes back for this long, then forwards everything.
    DelayFirstByte(Duration),
    /// Resets the client connection as soon as it is accepted.
    ResetOnConnect,
    /// Records the client's request (head plus `Content-Length` body), then resets it without
    /// contacting the target.
    CaptureThenReset,
    Passthrough,
}

/// Which connections of a proxy, counted from 0 in the order they are accepted, get its fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    from: usize,
    len: usize,
}

impl Window {
    /// Every connection.
    pub const ALL: Window = Window {
        from: 0,
        len: usize::MAX,
    };

    /// The first `len` connections.
    pub fn first(len: usize) -> Window {
        Window { from: 0, len }
    }

    /// The connection number `index` alone.
    pub fn nth(index: usize) -> Window {
        Window {
            from: index,
            len: 1,
        }
    }

    fn holds(self, accepted: usize) -> bool {
        accepted >= self.from && accepted - self.from < self.len
    }
}

type Captured = Arc<Mutex<Vec<Bytes>>>;

/// A running proxy; stops accepting when dropped.
#[derive(Debug)]
pub struct FaultProxy {
    addr: SocketAddr,
    captured: Captured,
    task: tokio::task::JoinHandle<()>,
}

impl FaultProxy {
    /// Binds `127.0.0.1:0` and forwards every connection to `target` through `fault`.
    pub async fn start(target: SocketAddr, fault: Fault) -> Result<FaultProxy, SupportError> {
        Self::start_in(target, fault, Window::ALL).await
    }

    /// [`FaultProxy::start`] for the connections of `window` only: the others pass through
    /// untouched, which is how a retry meets a healthy upstream after a cut.
    pub async fn start_in(
        target: SocketAddr,
        fault: Fault,
        window: Window,
    ) -> Result<FaultProxy, SupportError> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let captured = Captured::default();
        let sink = Arc::clone(&captured);
        let task = tokio::spawn(async move {
            let mut accepted = 0_usize;
            while let Ok((client, _)) = listener.accept().await {
                let sink = Arc::clone(&sink);
                let fault = if window.holds(accepted) {
                    fault
                } else {
                    Fault::Passthrough
                };
                accepted = accepted.saturating_add(1);
                tokio::spawn(async move {
                    if let Err(err) = serve(client, target, fault, sink).await {
                        eprintln!("fault proxy connection ended: {err}");
                    }
                });
            }
        });
        Ok(FaultProxy {
            addr,
            captured,
            task,
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Requests recorded by `CaptureThenReset`, in arrival order.
    pub fn captured_requests(&self) -> Vec<Bytes> {
        self.captured
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for FaultProxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve(
    mut client: TcpStream,
    target: SocketAddr,
    fault: Fault,
    sink: Captured,
) -> io::Result<()> {
    match fault {
        Fault::ResetOnConnect => reset(client),
        Fault::CaptureThenReset => {
            let request = read_request(&mut client).await?;
            sink.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request);
            reset(client)
        }
        Fault::Passthrough => {
            let mut upstream = TcpStream::connect(target).await?;
            tokio::io::copy_bidirectional(&mut client, &mut upstream)
                .await
                .map(drop)
        }
        Fault::DelayFirstByte(delay) => {
            let (mut cr, mut cw) = client.into_split();
            let (mut ur, mut uw) = TcpStream::connect(target).await?.into_split();
            tokio::select! {
                result = forward_delayed(&mut ur, &mut cw, delay) => result,
                () = pump_requests(&mut cr, &mut uw) => Ok(()),
            }
        }
        Fault::CutAfterFrames(frames) => {
            let (mut cr, mut cw) = client.into_split();
            let (mut ur, mut uw) = TcpStream::connect(target).await?.into_split();
            tokio::select! {
                result = forward_frames(&mut ur, &mut cw, frames) => result?,
                () = pump_requests(&mut cr, &mut uw) => {}
            }
            reset(cr.reunite(cw).map_err(io::Error::other)?)
        }
    }
}

/// Closes with RST instead of FIN.
fn reset(stream: TcpStream) -> io::Result<()> {
    stream.set_zero_linger()
}

/// Copies client bytes upstream; never completes, so the response direction decides the end.
async fn pump_requests(from: &mut OwnedReadHalf, to: &mut OwnedWriteHalf) {
    if let Err(err) = tokio::io::copy(from, to).await {
        eprintln!("fault proxy request copy ended: {err}");
    }
    std::future::pending::<()>().await;
}

async fn forward_delayed(
    from: &mut (impl AsyncRead + Unpin),
    to: &mut (impl AsyncWrite + Unpin),
    delay: Duration,
) -> io::Result<()> {
    let mut first = BytesMut::with_capacity(READ_BUF);
    let n = from.read_buf(&mut first).await?;
    tokio::time::sleep(delay).await;
    to.write_all(&first).await?;
    if n == 0 {
        return Ok(());
    }
    tokio::io::copy(from, to).await.map(drop)
}

async fn forward_frames(
    from: &mut (impl AsyncRead + Unpin),
    to: &mut (impl AsyncWrite + Unpin),
    frames: u32,
) -> io::Result<()> {
    let mut counter = ChunkCounter::new(frames);
    let mut buf = BytesMut::with_capacity(READ_BUF);
    loop {
        buf.clear();
        if from.read_buf(&mut buf).await? == 0 {
            return Ok(());
        }
        match counter.feed(&buf) {
            Some(end) => {
                to.write_all(buf.get(..end).unwrap_or_default()).await?;
                return to.flush().await;
            }
            None => to.write_all(&buf).await?,
        }
    }
}

/// Reads one request: the head, then as many body bytes as its `Content-Length` declares.
async fn read_request(client: &mut TcpStream) -> io::Result<Bytes> {
    let mut buf = BytesMut::with_capacity(READ_BUF);
    loop {
        if let Some(total) = request_len(&buf)
            && buf.len() >= total
        {
            return Ok(buf.split_to(total).freeze());
        }
        if client.read_buf(&mut buf).await? == 0 {
            return Ok(buf.freeze());
        }
    }
}

fn request_len(buf: &[u8]) -> Option<usize> {
    let head_len = buf.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
    let head = std::str::from_utf8(buf.get(..head_len)?).ok()?;
    let body_len = head
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    Some(head_len + body_len)
}

/// Finds where the `target`-th chunk of an HTTP/1.1 chunked response ends.
#[derive(Debug)]
struct ChunkCounter {
    target: u32,
    seen: u32,
    state: Parse,
}

#[derive(Debug, Clone, Copy)]
enum Parse {
    /// How many bytes of the `\r\n\r\n` head terminator matched so far.
    Head(usize),
    Size {
        size: u64,
        extension: bool,
    },
    SizeLf(u64),
    Data(u64),
    DataCr,
    DataLf,
    /// The last chunk or an unparsable body: nothing more to count.
    Done,
}

impl ChunkCounter {
    fn new(target: u32) -> ChunkCounter {
        ChunkCounter {
            target,
            seen: 0,
            state: Parse::Head(0),
        }
    }

    /// The offset in `bytes` just past the `target`-th chunk, once it is reached.
    fn feed(&mut self, bytes: &[u8]) -> Option<usize> {
        bytes.iter().enumerate().find_map(|(i, &b)| {
            self.state = self.step(b);
            let complete = matches!(
                self.state,
                Parse::Size {
                    size: 0,
                    extension: false
                }
            ) && self.seen == self.target;
            complete.then_some(i + 1)
        })
    }

    fn step(&mut self, b: u8) -> Parse {
        const TERMINATOR: &[u8; 4] = b"\r\n\r\n";
        match self.state {
            Parse::Head(matched) => match (TERMINATOR.get(matched) == Some(&b), b) {
                (true, _) if matched == 3 => Parse::Size {
                    size: 0,
                    extension: false,
                },
                (true, _) => Parse::Head(matched + 1),
                (false, b'\r') => Parse::Head(1),
                (false, _) => Parse::Head(0),
            },
            Parse::Size { size, .. } if b == b'\r' => Parse::SizeLf(size),
            Parse::Size { size, .. } if b == b';' => Parse::Size {
                size,
                extension: true,
            },
            Parse::Size {
                extension: true, ..
            } => self.state,
            Parse::Size { size, .. } => char::from(b)
                .to_digit(16)
                .and_then(|d| size.checked_mul(16)?.checked_add(u64::from(d)))
                .map_or(Parse::Done, |size| Parse::Size {
                    size,
                    extension: false,
                }),
            Parse::SizeLf(0) if b == b'\n' => Parse::Done,
            Parse::SizeLf(size) if b == b'\n' => Parse::Data(size),
            Parse::Data(1) => Parse::DataCr,
            Parse::Data(left) => Parse::Data(left - 1),
            Parse::DataCr if b == b'\r' => Parse::DataLf,
            Parse::DataLf if b == b'\n' => {
                self.seen += 1;
                Parse::Size {
                    size: 0,
                    extension: false,
                }
            }
            Parse::SizeLf(_) | Parse::DataCr | Parse::DataLf | Parse::Done => Parse::Done,
        }
    }
}
