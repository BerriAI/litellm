use bytes::{BufMut, Bytes, BytesMut};

/// The OpenAI stream terminator.
pub const DONE: &[u8] = b"data: [DONE]\n\n";

/// Frames one server-sent event. Line breaks inside `data` become one `data:` line each; line
/// breaks in `name` are dropped so an upstream-supplied name cannot start a new field.
pub fn encode_event(name: Option<&str>, data: &str) -> Bytes {
    let mut out = BytesMut::with_capacity(data.len() + 32);
    if let Some(name) = name {
        out.put_slice(b"event: ");
        let mut buf = [0_u8; 4];
        for c in name.chars().filter(|c| !matches!(c, '\r' | '\n')) {
            out.put_slice(c.encode_utf8(&mut buf).as_bytes());
        }
        out.put_u8(b'\n');
    }
    if data.contains(['\r', '\n']) {
        for line in data.replace("\r\n", "\n").replace('\r', "\n").split('\n') {
            put_data_line(&mut out, line);
        }
    } else {
        put_data_line(&mut out, data);
    }
    out.put_u8(b'\n');
    out.freeze()
}

fn put_data_line(out: &mut BytesMut, line: &str) {
    out.put_slice(b"data: ");
    out.put_slice(line.as_bytes());
    out.put_u8(b'\n');
}
