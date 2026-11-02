use std::str;

use bytes::{Buf, BufMut, Bytes, BytesMut};
use tokio_util::codec::{Decoder, Encoder};

use super::SseError;

const BOM: &[u8] = b"\xEF\xBB\xBF";
const MAX_BLOCK_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
    pub retry: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct SseCodec {
    past_bom: bool,
    scan: Scan,
}

impl Decoder for SseCodec {
    type Item = SseEvent;
    type Error = SseError;

    fn decode(&mut self, src: &mut BytesMut) -> Result<Option<SseEvent>, SseError> {
        if !self.skip_bom(src) {
            return Ok(None);
        }
        while let Some(end) = block_end(src, &mut self.scan) {
            within_cap(end)?;
            self.scan = Scan::default();
            if let Some(event) = event_in(&src.split_to(end))? {
                return Ok(Some(event));
            }
        }
        within_cap(src.len())?;
        Ok(None)
    }

    /// An event the stream ended inside of is dropped, as the SSE spec requires.
    fn decode_eof(&mut self, pending: &mut BytesMut) -> Result<Option<SseEvent>, SseError> {
        self.decode(pending)
    }
}

pub fn decode_all(wire: &[u8]) -> Result<Vec<SseEvent>, SseError> {
    let mut codec = SseCodec::default();
    let mut buffer = BytesMut::from(wire);
    let mut events = Vec::new();
    while let Some(event) = codec.decode_eof(&mut buffer)? {
        events.push(event);
    }
    Ok(events)
}

impl SseCodec {
    fn skip_bom(&mut self, src: &mut BytesMut) -> bool {
        skip_bom(&mut self.past_bom, src)
    }
}

fn event_in(block: &[u8]) -> Result<Option<SseEvent>, SseError> {
    Ok(lines(block)
        .map(|(line, _)| line)
        .take_while(|line| !line.is_empty())
        .try_fold(Pending::default(), Pending::apply)?
        .dispatch())
}

/// One event together with the exact wire bytes that carried it, for relays that forward a
/// provider's bytes untouched but still need to see each event go by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseBlock {
    pub bytes: Bytes,
    pub event: SseEvent,
}

#[derive(Clone, Debug, Default)]
pub struct SseBlockCodec {
    past_bom: bool,
    scan: Scan,
}

impl Decoder for SseBlockCodec {
    type Item = SseBlock;
    type Error = SseError;

    fn decode(&mut self, src: &mut BytesMut) -> Result<Option<SseBlock>, SseError> {
        self.decode_block(src, false)
    }

    fn decode_eof(&mut self, pending: &mut BytesMut) -> Result<Option<SseBlock>, SseError> {
        self.decode_block(pending, true)
    }
}

impl SseBlockCodec {
    fn decode_block(
        &mut self,
        src: &mut BytesMut,
        eof: bool,
    ) -> Result<Option<SseBlock>, SseError> {
        if !skip_bom(&mut self.past_bom, src) {
            return Ok(None);
        }
        while let Some(end) = block_end(src, &mut self.scan) {
            within_cap(end)?;
            if !eof && end == src.len() && src.ends_with(b"\r") {
                return Ok(None);
            }
            self.scan = Scan::default();
            let block = src.split_to(end);
            if let Some(event) = event_in(&block)? {
                return Ok(Some(SseBlock {
                    bytes: block.freeze(),
                    event,
                }));
            }
        }
        within_cap(src.len())?;
        Ok(None)
    }
}

fn skip_bom(past_bom: &mut bool, src: &mut BytesMut) -> bool {
    if *past_bom {
        return true;
    }
    if src.starts_with(BOM) {
        src.advance(BOM.len());
    } else if BOM.starts_with(src) {
        return false;
    }
    *past_bom = true;
    true
}

fn within_cap(len: usize) -> Result<(), SseError> {
    if len > MAX_BLOCK_BYTES {
        return Err(SseError::BlockTooLarge(len));
    }
    Ok(())
}

/// How far a codec has already looked into its buffer, so each decode call examines only the
/// bytes that arrived since the previous one.
#[derive(Clone, Copy, Debug, Default)]
struct Scan {
    /// Offset where the line being examined began.
    line_start: usize,
    /// Offset up to which that line's bytes were examined for a terminator.
    examined: usize,
}

/// End offset of the first complete block.
fn block_end(bytes: &[u8], scan: &mut Scan) -> Option<usize> {
    loop {
        let rest = bytes.get(scan.examined..)?;
        let end = scan.examined
            + rest
                .iter()
                .position(|byte| matches!(byte, b'\n' | b'\r'))
                .or_else(|| {
                    scan.examined = bytes.len();
                    None
                })?;
        let terminated = bytes.get(end..)?;
        if end == scan.line_start {
            return Some(end + terminator_len(terminated));
        }
        if terminated == b"\r" {
            // A trailing CR may be the first half of a CRLF that has not fully arrived.
            scan.examined = end;
            return None;
        }
        scan.line_start = end + terminator_len(terminated);
        scan.examined = scan.line_start;
    }
}

fn lines(bytes: &[u8]) -> impl Iterator<Item = (&[u8], usize)> {
    let mut cursor: usize = 0;
    std::iter::from_fn(move || {
        let rest = bytes.get(cursor..)?;
        let end = rest.iter().position(|byte| matches!(byte, b'\n' | b'\r'))?;
        let (line, terminated) = rest.split_at_checked(end)?;
        cursor += end + terminator_len(terminated);
        Some((line, cursor))
    })
}

fn terminator_len(terminated: &[u8]) -> usize {
    match terminated {
        [b'\r', b'\n', ..] => 2,
        _ => 1,
    }
}

#[derive(Default)]
struct Pending {
    event: Option<String>,
    data: Option<String>,
    id: Option<String>,
    retry: Option<u64>,
}

impl Pending {
    fn apply(self, line: &[u8]) -> Result<Self, SseError> {
        let (name, value) = split_field(line);
        Ok(match name {
            b"event" => Self {
                event: Some(str::from_utf8(value)?.to_owned()),
                ..self
            },
            b"data" => Self {
                data: Some(append_data(self.data, str::from_utf8(value)?)),
                ..self
            },
            b"id" if !value.contains(&0) => Self {
                id: Some(str::from_utf8(value)?.to_owned()),
                ..self
            },
            b"retry" => Self {
                retry: parse_retry(value).or(self.retry),
                ..self
            },
            _ => self,
        })
    }

    fn dispatch(self) -> Option<SseEvent> {
        Some(SseEvent {
            event: self.event,
            data: self.data?,
            id: self.id,
            retry: self.retry,
        })
    }
}

fn split_field(line: &[u8]) -> (&[u8], &[u8]) {
    let Some((name, from_colon)) = line
        .iter()
        .position(|byte| *byte == b':')
        .and_then(|colon| line.split_at_checked(colon))
    else {
        return (line, &[]);
    };
    let value = from_colon.get(1..).unwrap_or_default();
    (name, value.strip_prefix(b" ").unwrap_or(value))
}

/// No size check here: the data of one event never exceeds its block, and every block passed
/// `within_cap` before it is parsed.
fn append_data(buffer: Option<String>, line: &str) -> String {
    let mut data = match buffer {
        Some(mut existing) => {
            existing.push('\n');
            existing
        }
        None => String::new(),
    };
    data.push_str(line);
    data
}

fn parse_retry(value: &[u8]) -> Option<u64> {
    if !value.iter().all(u8::is_ascii_digit) {
        return None;
    }
    str::from_utf8(value).ok()?.parse().ok()
}

impl Encoder<SseEvent> for SseCodec {
    type Error = SseError;

    fn encode(&mut self, event: SseEvent, dst: &mut BytesMut) -> Result<(), SseError> {
        encode_event(event, dst)
    }
}

/// Appends one event to `dst`. The single SSE writer: a line break in `event` or `id` is
/// rejected, and line breaks in `data` start a new `data:` line each.
pub fn encode_event(event: SseEvent, dst: &mut BytesMut) -> Result<(), SseError> {
    if event.event.as_deref().is_some_and(has_line_break) {
        return Err(SseError::ForbiddenCharacter("event"));
    }
    if event
        .id
        .as_deref()
        .is_some_and(|id| has_line_break(id) || id.contains('\0'))
    {
        return Err(SseError::ForbiddenCharacter("id"));
    }
    if let Some(name) = event.event {
        dst.put_slice(format!("event: {name}\n").as_bytes());
    }
    put_data_lines(dst, &event.data);
    if let Some(id) = event.id {
        dst.put_slice(format!("id: {id}\n").as_bytes());
    }
    if let Some(retry) = event.retry {
        dst.put_slice(format!("retry: {retry}\n").as_bytes());
    }
    dst.put_u8(b'\n');
    Ok(())
}

/// One `data:` line per line of `data`; CRLF, CR and LF each end a line.
fn put_data_lines(dst: &mut BytesMut, data: &str) {
    let mut rest = data;
    while let Some(end) = rest.find(['\r', '\n']) {
        let (line, tail) = rest.split_at(end);
        put_data_line(dst, line);
        rest = tail
            .strip_prefix("\r\n")
            .or_else(|| tail.strip_prefix(['\r', '\n']))
            .unwrap_or_default();
    }
    put_data_line(dst, rest);
}

fn put_data_line(dst: &mut BytesMut, line: &str) {
    dst.put_slice(b"data: ");
    dst.put_slice(line.as_bytes());
    dst.put_u8(b'\n');
}

fn has_line_break(text: &str) -> bool {
    text.contains(['\r', '\n'])
}
