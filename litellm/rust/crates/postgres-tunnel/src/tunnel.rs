use std::{
    fmt::Display,
    future::Future,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use bytes::{BufMut, Bytes, BytesMut};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadHalf, WriteHalf, split},
    time::timeout,
};

use crate::{
    Error, Login, Target,
    error::Kind,
    frames::{Frame, Frames},
    login::{LoggedIn, log_in},
    opening::{CANCEL_REQUEST, Opening, read_opening},
    upstream::Stream,
};

const OPENING_WAIT: Duration = Duration::from_secs(30);
const CANCEL_WAIT: Duration = Duration::from_secs(10);
const CHUNK: usize = 64 * 1024;

const COMMAND_COMPLETE: u8 = b'C';
const ERROR_RESPONSE: u8 = b'E';
const BACKEND_KEY: u8 = b'K';
const READY_FOR_QUERY: u8 = b'Z';
const TERMINATE: u8 = b'X';

/// Something a log should say about a connection. It never holds the text of a statement or a value from the database.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Done {
    /// `connect`, `cancel`, or the kind of statement, like `SELECT`.
    pub action: String,
    pub rows: Option<u64>,
    /// A short name for what went wrong, or the code the database gave.
    pub failure: Option<String>,
}

/// Serves one client connection until either side ends it or `stop` resolves. A query that is still running when the
/// client is gone is cancelled, since the database would otherwise finish it.
pub async fn serve<C>(
    mut client: C,
    target: &Target,
    login: &Login,
    done: impl Fn(Done) + Send + Sync,
    stop: impl Future<Output = ()> + Send,
) where
    C: AsyncRead + AsyncWrite + Send + Unpin,
{
    let opening = timeout(OPENING_WAIT, read_opening(&mut client)).await;
    let start = match opening.map_err(|_| Error::TimedOut) {
        Ok(Ok(Opening::Start(start))) => start,
        Ok(Ok(Opening::Cancel(message))) => {
            done(finished("cancel", cancel(target, &message).await.err()));
            return;
        }
        Ok(Err(error)) => return done(finished("connect", Some(Error::Opening(error)))),
        Err(error) => return done(finished("connect", Some(error))),
    };
    match log_in(target, login, &start).await {
        Ok(connection) => pass_both_ways(client, connection, target, &done, stop).await,
        Err(error) => {
            let told = fatal(&error);
            done(finished("connect", Some(error)));
            // The client may be gone, and there is nobody else to tell
            let _ = client.write_all(&told).await;
            let _ = client.shutdown().await;
        }
    }
}

fn finished(action: &str, error: Option<Error>) -> Done {
    if let Some(error) = &error {
        tracing::warn!(reason = %litellm_error::Report::new(error), "a database connection failed");
    }
    Done {
        action: action.to_owned(),
        rows: None,
        failure: error.map(|error| <&str>::from(error.kind()).to_owned()),
    }
}

async fn pass_both_ways<C>(
    client: C,
    LoggedIn { upstream, first }: LoggedIn,
    target: &Target,
    done: &(impl Fn(Done) + Send + Sync),
    stop: impl Future<Output = ()> + Send,
) where
    C: AsyncRead + AsyncWrite + Send + Unpin,
{
    let (from_client, to_client) = split(client);
    let (from_database, to_database) = split(upstream);
    let said_goodbye = AtomicBool::new(false);
    let mut answers = Answers {
        frames: Frames::keeping(&[COMMAND_COMPLETE, ERROR_RESPONSE, BACKEND_KEY]),
        connected: false,
        cancel_message: None,
        done,
    };
    let client_left = tokio::select! {
        _ = answers.pass(first, from_database, to_client) => false,
        _ = pass_questions(from_client, to_database, &said_goodbye) => true,
        () = stop => true,
    };
    if let Some(message) = answers.cancel_message
        && client_left
        && !said_goodbye.load(Ordering::Relaxed)
        && let Err(error) = cancel(target, &message).await
    {
        tracing::warn!(reason = %litellm_error::Report::new(&error), "a running query could not be cancelled");
    }
}

/// Returns when the client is gone, or sent something that isn't Postgres.
async fn pass_questions<C>(
    mut from: ReadHalf<C>,
    mut to: WriteHalf<Box<dyn Stream>>,
    said_goodbye: &AtomicBool,
) -> Option<()>
where
    C: AsyncRead + AsyncWrite,
{
    let mut frames = Frames::keeping(&[]);
    let mut chunk = BytesMut::with_capacity(CHUNK);
    loop {
        chunk.clear();
        if from.read_buf(&mut chunk).await.ok()? == 0 {
            return None;
        }
        if frames
            .read(&chunk)?
            .iter()
            .any(|frame| frame.tag == TERMINATE)
        {
            said_goodbye.store(true, Ordering::Relaxed);
        }
        to.write_all(&chunk).await.ok()?;
        to.flush().await.ok()?;
    }
}

struct Answers<'a, D> {
    frames: Frames,
    connected: bool,
    cancel_message: Option<Bytes>,
    done: &'a D,
}

impl<D: Fn(Done)> Answers<'_, D> {
    /// Returns when the database ended the connection, or the client can't be written to.
    async fn pass<C>(
        &mut self,
        first: BytesMut,
        mut from: ReadHalf<Box<dyn Stream>>,
        mut to: WriteHalf<C>,
    ) -> Option<()>
    where
        C: AsyncRead + AsyncWrite,
    {
        let mut chunk = first;
        loop {
            for frame in self.frames.read(&chunk)? {
                self.note(frame);
            }
            to.write_all(&chunk).await.ok()?;
            to.flush().await.ok()?;
            chunk.clear();
            chunk.reserve(CHUNK);
            if from.read_buf(&mut chunk).await.ok()? == 0 {
                return to.shutdown().await.ok();
            }
        }
    }

    fn note(&mut self, Frame { tag, body }: Frame) {
        match tag {
            READY_FOR_QUERY if !self.connected => {
                self.connected = true;
                (self.done)(finished("connect", None));
            }
            BACKEND_KEY => self.cancel_message = Some(cancel_message(&body)),
            COMMAND_COMPLETE => (self.done)(completed(&body)),
            ERROR_RESPONSE => (self.done)(Done {
                action: if self.connected {
                    "statement"
                } else {
                    "connect"
                }
                .to_owned(),
                rows: None,
                failure: Some(sql_state(&body)),
            }),
            _ => {}
        }
    }
}

/// Reads a tag like `SELECT 3` or `INSERT 0 5`. The last number is how many rows it was about.
fn completed(body: &[u8]) -> Done {
    let tag = String::from_utf8_lossy(body);
    let tag = tag.trim_end_matches('\0');
    Done {
        action: tag
            .trim_end_matches(|last: char| last.is_ascii_digit() || last == ' ')
            .to_owned(),
        rows: tag
            .rsplit(' ')
            .next()
            .and_then(|number| number.parse().ok()),
        failure: None,
    }
}

/// The code in an error message, which is the one part of it that never holds a value.
fn sql_state(body: &[u8]) -> String {
    body.split(|byte| *byte == 0)
        .find_map(|field| field.strip_prefix(b"C"))
        .map_or_else(
            || "unknown".to_owned(),
            |code| String::from_utf8_lossy(code).into_owned(),
        )
}

fn cancel_message(key: &[u8]) -> Bytes {
    let mut message = BytesMut::with_capacity(key.len() + 8);
    message.put_u32(key.len() as u32 + 8);
    message.put_u32(CANCEL_REQUEST);
    message.put_slice(key);
    message.freeze()
}

async fn cancel(target: &Target, message: &[u8]) -> Result<(), Error> {
    let mut upstream = target.connect().await?;
    upstream.write_all(message).await.map_err(Error::Lost)?;
    upstream.flush().await.map_err(Error::Lost)?;
    // The database answers a cancel by closing the connection. Leaving earlier could drop the request
    let _ = timeout(CANCEL_WAIT, upstream.read_u8()).await;
    Ok(())
}

/// What a client shows when it can't connect.
fn fatal(error: &Error) -> BytesMut {
    let code = match error.kind() {
        Kind::Login => "28000",
        Kind::Opening => "08P01",
        Kind::Unreachable | Kind::TimedOut | Kind::Tls | Kind::Lost => "08006",
    };
    let mut message = BytesMut::new();
    let field = |message: &mut BytesMut, kind: u8, text: &dyn Display| {
        message.put_u8(kind);
        message.put_slice(text.to_string().as_bytes());
        message.put_u8(0);
    };
    message.put_u8(ERROR_RESPONSE);
    message.put_u32(0);
    field(&mut message, b'S', &"FATAL");
    field(&mut message, b'V', &"FATAL");
    field(&mut message, b'C', &code);
    field(&mut message, b'M', &format_args!("LiteLLM: {error}"));
    message.put_u8(0);
    let length = message.len() as u32 - 1;
    message[1..5].copy_from_slice(&length.to_be_bytes());
    message
}
