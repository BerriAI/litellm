use std::{mem, sync::Arc};

use litellm_postgres_tunnel::{Done, Encryption, Login, Target, serve};
use litellm_secret_value::SecretValue;
use pyo3::prelude::*;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, DuplexStream, ReadHalf, WriteHalf, duplex, split},
    sync::{Mutex, oneshot},
};

const CHUNK: usize = 64 * 1024;

/// What a log should say about one step of a connection.
#[pyclass(frozen, get_all)]
pub(crate) struct RustTunnelDone {
    action: String,
    rows: Option<u64>,
    failure: Option<String>,
}

impl From<Done> for RustTunnelDone {
    fn from(done: Done) -> Self {
        Self {
            action: done.action,
            rows: done.rows,
            failure: done.failure,
        }
    }
}

/// One client connection to a database. Python carries its bytes, and it ends when this object goes away.
#[pyclass(frozen)]
pub(crate) struct RustPostgresTunnel {
    to_tunnel: Arc<Mutex<WriteHalf<DuplexStream>>>,
    from_tunnel: Arc<Mutex<ReadHalf<DuplexStream>>>,
    noted: Arc<parking_lot::Mutex<Vec<Done>>>,
    running: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
}

#[pymethods]
impl RustPostgresTunnel {
    #[new]
    #[pyo3(signature = (*, host, port, database, username, password, encrypted, authority_pem))]
    fn new(
        host: String,
        port: u16,
        database: String,
        username: String,
        password: String,
        encrypted: bool,
        authority_pem: Option<String>,
    ) -> PyResult<Self> {
        let target = Target {
            host,
            port,
            database,
            encryption: if encrypted {
                Encryption::Verified { authority_pem }
            } else {
                Encryption::Off
            },
        };
        let login = Login {
            username,
            password: SecretValue::new(password),
        };
        let (client, tunnel_end) = duplex(CHUNK);
        let (from_tunnel, to_tunnel) = split(client);
        let noted = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let notes = Arc::clone(&noted);
        let (running, over) = oneshot::channel::<()>();
        litellm_call_scope::spawn_detached_on(
            &litellm_host_python::runtime_handle()?,
            async move {
                let done = |done| notes.lock().push(done);
                // Resolves when the sender is used or dropped, and both mean the connection is over
                let stop = async { drop(over.await) };
                serve(tunnel_end, &target, &login, done, stop).await;
            },
        );
        Ok(Self {
            to_tunnel: Arc::new(Mutex::new(to_tunnel)),
            from_tunnel: Arc::new(Mutex::new(from_tunnel)),
            noted,
            running: parking_lot::Mutex::new(Some(running)),
        })
    }

    /// `False` when the connection is over.
    fn send<'py>(&self, py: Python<'py>, sent: Vec<u8>) -> PyResult<Bound<'py, PyAny>> {
        let to_tunnel = Arc::clone(&self.to_tunnel);
        crate::execution::run_async_value(py, async move {
            Ok(to_tunnel.lock().await.write_all(&sent).await.is_ok())
        })
    }

    /// The client is gone. What it sent before still reaches the database.
    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let to_tunnel = Arc::clone(&self.to_tunnel);
        crate::execution::run_async_value(py, async move {
            // It fails only when the connection is already over
            let _ = to_tunnel.lock().await.shutdown().await;
            Ok(())
        })
    }

    /// The next bytes for the client, empty when the connection is over, and what was done since the last call.
    fn receive<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (from_tunnel, noted) = (Arc::clone(&self.from_tunnel), Arc::clone(&self.noted));
        crate::execution::run_async_value(py, async move {
            let mut chunk = Vec::with_capacity(CHUNK);
            from_tunnel.lock().await.read_buf(&mut chunk).await?;
            let done = mem::take(&mut *noted.lock());
            let done: Vec<_> = done.into_iter().map(RustTunnelDone::from).collect();
            Ok((chunk, done))
        })
    }

    /// Ends the connection now, and the query that is running on it.
    fn close(&self) {
        drop(self.running.lock().take());
    }
}
