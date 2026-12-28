//! A client and a database that both speak the raw protocol, with the tunnel between them.

use std::{
    future::pending,
    sync::{Arc, Mutex},
    time::Duration,
};

use litellm_postgres_tunnel::{Done, Encryption, Login, Target, serve};
use litellm_secret_value::SecretValue;
use rstest::{fixture, rstest};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, DuplexStream, duplex},
    net::{TcpListener, TcpStream},
    sync::Notify,
    task::JoinHandle,
    time::timeout,
};

const TLS_REQUEST: [u8; 8] = [0, 0, 0, 8, 4, 210, 22, 47];
const LOGGED_IN: &[u8] = b"R\0\0\0\x08\0\0\0\0";
const KEY: &[u8] = b"K\0\0\0\x0c\0\0\0\x07\0\0\0\x09";
const READY: &[u8] = b"Z\0\0\0\x05I";
const CANCEL: &[u8] = b"\0\0\0\x10\x04\xd2\x16\x2e\0\0\0\x07\0\0\0\x09";

fn message(tag: u8, body: &[u8]) -> Vec<u8> {
    let length = (body.len() as u32 + 4).to_be_bytes();
    [&[tag], &length[..], body].concat()
}

fn start(settings: &[&str]) -> Vec<u8> {
    let mut body = vec![0, 3, 0, 0];
    for setting in settings {
        body.extend_from_slice(setting.as_bytes());
        body.push(0);
    }
    body.push(0);
    let length = (body.len() as u32 + 4).to_be_bytes();
    [&length[..], &body].concat()
}

struct Setup {
    client: DuplexStream,
    database: TcpListener,
    noted: Arc<Mutex<Vec<Done>>>,
    stop: Arc<Notify>,
    tunnel: JoinHandle<()>,
}

#[fixture]
async fn setup() -> Setup {
    let database = TcpListener::bind("127.0.0.1:0").await.expect("a free port");
    let target = Target {
        host: "127.0.0.1".to_owned(),
        port: database.local_addr().expect("it listens").port(),
        database: "analytics".to_owned(),
        encryption: Encryption::Off,
    };
    let login = Login {
        username: "reader".to_owned(),
        password: SecretValue::new("credential-value"),
    };
    let (client, tunnel_end) = duplex(1024);
    let noted = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(Notify::new());
    let (notes, stopped) = (Arc::clone(&noted), Arc::clone(&stop));
    let tunnel = litellm_call_scope::spawn_detached(async move {
        let done = |done| notes.lock().expect("not poisoned").push(done);
        serve(tunnel_end, &target, &login, done, stopped.notified()).await;
    });
    Setup {
        client,
        database,
        noted,
        stop,
        tunnel,
    }
}

impl Setup {
    async fn accept(&self) -> TcpStream {
        let accepted = timeout(Duration::from_secs(5), self.database.accept()).await;
        accepted.expect("the tunnel connects").expect("it works").0
    }

    /// A client and a database that are past the login, with the start message the database got.
    async fn connected(&mut self, settings: &[&str]) -> (TcpStream, Vec<u8>) {
        self.client.write_all(&start(settings)).await.expect("open");
        let mut database = self.accept().await;
        let length = database.read_u32().await.expect("a start message") as usize;
        let mut started = vec![0; length - 4];
        database.read_exact(&mut started).await.expect("all of it");
        let greeting = [LOGGED_IN, KEY, READY].concat();
        database.write_all(&greeting).await.expect("open");
        assert_eq!(read(&mut self.client, greeting.len()).await, greeting);
        (database, started)
    }

    fn noted(&self) -> Vec<(String, Option<u64>, Option<String>)> {
        let noted = self.noted.lock().expect("not poisoned");
        noted
            .iter()
            .map(|done| (done.action.clone(), done.rows, done.failure.clone()))
            .collect()
    }
}

async fn read(from: &mut (impl AsyncReadExt + Unpin), length: usize) -> Vec<u8> {
    let mut bytes = vec![0; length];
    let read = timeout(Duration::from_secs(5), from.read_exact(&mut bytes)).await;
    read.expect("in time").expect("enough bytes");
    bytes
}

async fn rest(from: &mut (impl AsyncReadExt + Unpin)) -> Vec<u8> {
    let mut bytes = Vec::new();
    let read = timeout(Duration::from_secs(5), from.read_to_end(&mut bytes)).await;
    read.expect("in time").expect("a clean end");
    bytes
}

#[rstest]
#[tokio::test]
async fn the_stored_user_and_database_replace_what_the_client_asked_for(
    #[future(awt)] mut setup: Setup,
) {
    setup.client.write_all(&TLS_REQUEST).await.expect("open");
    assert_eq!(read(&mut setup.client, 1).await, b"N");

    let asked = [
        "user",
        "postgres",
        "database",
        "secrets",
        "replication",
        "true",
        "application_name",
        "psql",
    ];
    let (_database, started) = setup.connected(&asked).await;

    assert_eq!(
        started,
        b"\0\x03\0\0user\0reader\0database\0analytics\0application_name\0psql\0\0"
    );
    assert_eq!(setup.noted(), [("connect".to_owned(), None, None)]);
}

#[rstest]
#[case::rows_read(message(b'C', b"SELECT 42\0"), "SELECT", Some(42), None)]
#[case::rows_written(message(b'C', b"INSERT 0 5\0"), "INSERT", Some(5), None)]
#[case::no_rows(message(b'C', b"CREATE TABLE\0"), "CREATE TABLE", None, None)]
#[case::failed(
    message(
        b'E',
        b"SERROR\0VERROR\0C42501\0Mpermission denied for table C_salaries\0\0"
    ),
    "statement",
    None,
    Some("42501")
)]
#[tokio::test]
async fn each_statement_is_noted_and_both_sides_get_every_byte(
    #[future(awt)] mut setup: Setup,
    #[case] answer: Vec<u8>,
    #[case] action: &str,
    #[case] rows: Option<u64>,
    #[case] failure: Option<&str>,
) {
    let (mut database, _) = setup.connected(&[]).await;
    let question = message(b'Q', b"select a secret\0");
    let answer = [message(b'D', &vec![7; 5000]), answer, READY.to_vec()].concat();

    setup.client.write_all(&question).await.expect("open");
    assert_eq!(read(&mut database, question.len()).await, question);
    database.write_all(&answer).await.expect("open");
    assert_eq!(read(&mut setup.client, answer.len()).await, answer);

    let noted = setup.noted();
    assert_eq!(noted.len(), 2);
    assert_eq!(
        noted[1],
        (action.to_owned(), rows, failure.map(str::to_owned))
    );
}

#[rstest]
#[tokio::test]
async fn a_client_can_cancel_its_query_on_another_connection(#[future(awt)] mut setup: Setup) {
    setup.client.write_all(CANCEL).await.expect("open");

    let mut database = setup.accept().await;
    assert_eq!(read(&mut database, CANCEL.len()).await, CANCEL);
    drop(database);

    setup.tunnel.await.expect("it ends");
    let noted = setup.noted.lock().expect("not poisoned");
    assert_eq!(noted[0].action, "cancel");
}

#[derive(Clone, Copy)]
enum Ending {
    ClientVanishes,
    SessionEnds,
}

#[rstest]
#[case::client_vanishes(Ending::ClientVanishes)]
#[case::session_ends(Ending::SessionEnds)]
#[tokio::test]
async fn a_query_is_cancelled_when_nobody_waits_for_it(
    #[future(awt)] mut setup: Setup,
    #[case] ending: Ending,
) {
    let (mut database, _) = setup.connected(&[]).await;
    let question = message(b'Q', b"select pg_sleep(600)\0");
    setup.client.write_all(&question).await.expect("open");
    read(&mut database, question.len()).await;

    match ending {
        Ending::ClientVanishes => setup.client = duplex(1).0,
        Ending::SessionEnds => setup.stop.notify_one(),
    }

    let mut cancelling = setup.accept().await;
    assert_eq!(read(&mut cancelling, CANCEL.len()).await, CANCEL);
}

#[rstest]
#[tokio::test]
async fn a_client_that_says_goodbye_needs_no_cancelling(#[future(awt)] mut setup: Setup) {
    let (mut database, _) = setup.connected(&[]).await;
    let goodbye = message(b'X', b"");
    setup.client.write_all(&goodbye).await.expect("open");
    assert_eq!(read(&mut database, goodbye.len()).await, goodbye);
    setup.client = duplex(1).0;

    timeout(Duration::from_secs(5), setup.tunnel)
        .await
        .expect("it ends without another connection")
        .expect("no panic");
}

#[rstest]
#[tokio::test]
async fn a_password_is_never_sent_without_encryption(
    #[future(awt)] mut setup: Setup,
    #[values(&b"R\0\0\0\x08\0\0\0\x03"[..], &b"R\0\0\0\x0c\0\0\0\x05salt"[..])] asks: &[u8],
) {
    setup.client.write_all(&start(&[])).await.expect("open");
    let mut database = setup.accept().await;
    let length = database.read_u32().await.expect("a start message") as usize;
    read(&mut database, length - 4).await;
    database.write_all(asks).await.expect("open");

    assert_eq!(rest(&mut database).await, b"");
    let told = String::from_utf8(rest(&mut setup.client).await).expect("text");
    assert!(told.starts_with('E') && told.contains("C28000\0MLiteLLM: "));
    let failure = Some("login_refused".to_owned());
    assert_eq!(setup.noted(), [("connect".to_owned(), None, failure)]);
}

#[rstest]
#[tokio::test]
async fn a_refusal_by_the_database_after_the_login_reaches_the_client(
    #[future(awt)] mut setup: Setup,
) {
    setup.client.write_all(&start(&[])).await.expect("open");
    let mut database = setup.accept().await;
    let refusal = message(b'E', b"SFATAL\0C3D000\0Mdatabase does not exist\0\0");
    let sent = [LOGGED_IN, &refusal].concat();
    database.write_all(&sent).await.expect("open");
    drop(database);

    assert_eq!(rest(&mut setup.client).await, sent);
    let failure = Some("3D000".to_owned());
    assert_eq!(setup.noted(), [("connect".to_owned(), None, failure)]);
}

#[rstest]
#[case::http(b"GET / HTTP/1.1\r\n\r\n")]
#[case::too_short(&[0, 0, 0, 4, 0, 0, 0, 0])]
#[tokio::test]
async fn something_that_is_not_postgres_never_reaches_the_database(#[case] sent: &[u8]) {
    let (mut client, tunnel_end) = duplex(1024);
    client.write_all(sent).await.expect("open");
    let noted = Mutex::new(Vec::new());
    let nowhere = Target {
        host: "127.0.0.1".to_owned(),
        port: 0,
        database: String::new(),
        encryption: Encryption::Off,
    };
    let login = Login {
        username: String::new(),
        password: SecretValue::new(""),
    };

    let done = |done: Done| noted.lock().expect("not poisoned").push(done);
    serve(tunnel_end, &nowhere, &login, done, pending()).await;

    let noted = noted.lock().expect("not poisoned");
    assert_eq!(noted[0].failure.as_deref(), Some("invalid_opening"));
}
