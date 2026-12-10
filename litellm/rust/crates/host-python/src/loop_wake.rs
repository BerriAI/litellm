use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::Mutex;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

/// The thread-safe half of a [`LoopWake`]: Rust tasks report completions here without the GIL, and
/// only the first completion since the loop last drained writes a byte to wake it.
pub(crate) struct Completions {
    finished: Mutex<Vec<(u64, PyResult<()>)>>,
    armed: AtomicBool,
    writer: UnixStream,
}

impl Completions {
    pub(crate) fn finish(&self, id: u64, result: PyResult<()>) {
        self.finished.lock().push((id, result));
        if !self.armed.swap(true, Ordering::AcqRel) {
            let _ = (&self.writer).write(&[1]);
        }
    }
}

/// One per asyncio loop: resolves the futures of every Rust task that finished since the loop last
/// ran it, from a single reader callback, so N streams cost one wakeup instead of N cross-thread
/// `call_soon_threadsafe` calls made under the GIL.
#[pyclass(frozen)]
pub(crate) struct LoopWake {
    completions: Arc<Completions>,
    reader: UnixStream,
    waiting: Mutex<HashMap<u64, Py<PyAny>>>,
    next_id: AtomicU64,
}

#[pymethods]
impl LoopWake {
    fn drain(&self, py: Python<'_>) {
        let mut sink = [0_u8; 256];
        while matches!((&self.reader).read(&mut sink), Ok(read) if read > 0) {}
        self.completions.armed.store(false, Ordering::Release);
        let finished = std::mem::take(&mut *self.completions.finished.lock());
        for (id, result) in finished {
            let Some(future) = self.waiting.lock().remove(&id) else {
                continue;
            };
            if let Err(error) = settle(future.bind(py), result) {
                error.write_unraisable(py, None);
            }
        }
    }
}

fn settle(future: &Bound<'_, PyAny>, result: PyResult<()>) -> PyResult<()> {
    let py = future.py();
    if future.call_method0(intern!(py, "done"))?.is_truthy()? {
        return Ok(());
    }
    match result {
        Ok(()) => future.call_method1(intern!(py, "set_result"), (py.None(),))?,
        Err(error) => future.call_method1(intern!(py, "set_exception"), (error.into_value(py),))?,
    };
    Ok(())
}

static WAKES: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn loop_wake<'py>(event_loop: &Bound<'py, PyAny>) -> PyResult<Bound<'py, LoopWake>> {
    let py = event_loop.py();
    let wakes = WAKES
        .get_or_try_init(py, || {
            Ok::<_, PyErr>(
                py.import("weakref")?
                    .getattr("WeakKeyDictionary")?
                    .call0()?
                    .unbind(),
            )
        })?
        .bind(py);
    let found = wakes.call_method1(intern!(py, "get"), (event_loop,))?;
    if let Ok(found) = found.cast_into::<LoopWake>() {
        return Ok(found);
    }
    let (reader, writer) = UnixStream::pair()?;
    reader.set_nonblocking(true)?;
    writer.set_nonblocking(true)?;
    let fd = reader.as_raw_fd();
    let wake = Bound::new(
        py,
        LoopWake {
            completions: Arc::new(Completions {
                finished: Mutex::new(Vec::new()),
                armed: AtomicBool::new(false),
                writer,
            }),
            reader,
            waiting: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(0),
        },
    )?;
    event_loop.call_method1(
        intern!(py, "add_reader"),
        (fd, wake.getattr(intern!(py, "drain"))?),
    )?;
    wakes.set_item(event_loop, &wake)?;
    Ok(wake)
}

/// Registers a new future on `event_loop` and returns it with the handle a Rust task settles it through.
pub(crate) fn register<'py>(
    event_loop: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Arc<Completions>, u64)> {
    let wake = loop_wake(event_loop)?;
    let wake = wake.get();
    let future = event_loop.call_method0(intern!(event_loop.py(), "create_future"))?;
    let id = wake.next_id.fetch_add(1, Ordering::Relaxed);
    wake.waiting.lock().insert(id, future.clone().unbind());
    Ok((future, Arc::clone(&wake.completions), id))
}
