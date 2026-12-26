//! What a client says before it is logged in: whether it wants TLS, that it wants another connection's query
//! cancelled, or who it is and what settings it wants.

use std::io;

use bytes::{BufMut, Bytes, BytesMut};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

const LONGEST_OPENING: usize = 10_000;
const TLS_REQUEST: u32 = 80_877_103;
const GSS_REQUEST: u32 = 80_877_104;
pub const CANCEL_REQUEST: u32 = 80_877_102;

/// Settings the tunnel decides on, whatever the client asks for.
const DECIDED: [&[u8]; 3] = [b"user", b"database", b"replication"];

#[derive(Debug, PartialEq)]
pub enum Opening {
    /// The whole message, which names the query by a secret only its own client was told.
    Cancel(Bytes),
    Start(Start),
}

#[derive(Debug, PartialEq)]
pub struct Start {
    version: u32,
    settings: Vec<(Bytes, Bytes)>,
}

impl Start {
    /// The client's own settings, for this user and database.
    pub fn message(&self, user: &str, database: &str) -> BytesMut {
        let mut message = BytesMut::new();
        message.put_u32(0);
        message.put_u32(self.version);
        let decided = [
            (&b"user"[..], user.as_bytes()),
            (&b"database"[..], database.as_bytes()),
        ];
        let asked = self
            .settings
            .iter()
            .map(|(name, value)| (&name[..], &value[..]));
        for (name, value) in decided.into_iter().chain(asked) {
            message.put_slice(name);
            message.put_u8(0);
            message.put_slice(value);
            message.put_u8(0);
        }
        message.put_u8(0);
        let length = message.len() as u32;
        message[..4].copy_from_slice(&length.to_be_bytes());
        message
    }
}

/// Reads up to the client's cancel or start message. The client is told that there is no TLS, since it reaches the
/// tunnel over a connection that already has it.
pub async fn read_opening<C>(client: &mut C) -> io::Result<Opening>
where
    C: AsyncRead + AsyncWrite + Unpin,
{
    for _ in 0..3 {
        let length = client.read_u32().await? as usize;
        if !(8..=LONGEST_OPENING).contains(&length) {
            return Err(not_postgres());
        }
        let mut body = vec![0; length - 4];
        client.read_exact(&mut body).await?;
        let body = Bytes::from(body);
        let version = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
        match version {
            TLS_REQUEST | GSS_REQUEST => client.write_all(b"N").await?,
            CANCEL_REQUEST => {
                let mut whole = BytesMut::with_capacity(length);
                whole.put_u32(length as u32);
                whole.put_slice(&body);
                return Ok(Opening::Cancel(whole.freeze()));
            }
            _ if version >> 16 == 3 => {
                return Ok(Opening::Start(Start {
                    version,
                    settings: settings(&body.slice(4..))?,
                }));
            }
            _ => return Err(not_postgres()),
        }
    }
    Err(not_postgres())
}

fn settings(body: &Bytes) -> io::Result<Vec<(Bytes, Bytes)>> {
    let mut parts = body.split(|byte| *byte == 0);
    let mut found = Vec::new();
    loop {
        match parts.next() {
            Some([]) => return Ok(found),
            Some(name) => {
                let value = parts.next().ok_or_else(not_postgres)?;
                if !DECIDED.contains(&name) {
                    found.push((body.slice_ref(name), body.slice_ref(value)));
                }
            }
            None => return Err(not_postgres()),
        }
    }
}

fn not_postgres() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "not a Postgres opening message")
}
