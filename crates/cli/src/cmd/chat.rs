use std::path::{Path, PathBuf};

use clap::Args;
use futures_util::StreamExt as _;
use litellm_client::protocol::chat::Request;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use serde_json::{Value, json};

use super::Ctx;
use super::agents::ensure_integration_key;
use crate::exit::CliError;
use crate::store::write_private;

const AGENT: &str = "chat";
const PROMPT: &str = "you> ";

#[derive(Debug, Args)]
pub struct ChatArgs {
    /// The model to talk to (default: `default_model` of the profile, else the first listed).
    #[arg(long)]
    pub model: Option<String>,
}

/// What a line typed at the prompt means.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    Empty,
    Message(String),
    Model(Option<String>),
    Save(String),
    Load(String),
    History,
    Clear,
    Exit,
    /// A slash command this REPL does not have.
    Unknown(String),
}

/// A line starting with `/` is a command and is never sent as a message.
pub fn parse_input(line: &str) -> Input {
    let line = line.trim();
    if line.is_empty() {
        return Input::Empty;
    }
    let Some(command) = line.strip_prefix('/') else {
        return Input::Message(line.to_owned());
    };
    let (name, argument) = command
        .split_once(char::is_whitespace)
        .map_or((command, ""), |(n, a)| (n, a.trim()));
    let argument = (!argument.is_empty()).then(|| argument.to_owned());
    match (name, argument) {
        ("model", argument) => Input::Model(argument),
        ("save", Some(file)) => Input::Save(file),
        ("load", Some(file)) => Input::Load(file),
        ("history", _) => Input::History,
        ("clear", _) => Input::Clear,
        ("exit" | "quit", _) => Input::Exit,
        _ => Input::Unknown(line.to_owned()),
    }
}

/// The conversation: messages only. It never holds a key.
#[derive(Debug, Default, Clone)]
pub struct Session {
    pub model: String,
    pub messages: Vec<Value>,
}

impl Session {
    pub fn push(&mut self, role: &str, content: &str) {
        self.messages
            .push(json!({"role": role, "content": content}));
    }

    /// Writes the messages (mode 0600: they are a conversation).
    pub fn save(&self, path: &Path) -> Result<(), CliError> {
        let text =
            serde_json::to_vec_pretty(&json!({"model": self.model, "messages": self.messages}))
                .map_err(|e| CliError::other(e.to_string()))?;
        Ok(write_private(path, &text)?)
    }

    pub fn load(path: &Path) -> Result<Session, CliError> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            CliError::usage(format!("cannot read {}: {}", path.display(), e.kind()))
        })?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|_| CliError::usage("the session file is not valid JSON"))?;
        let messages = value
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| CliError::usage("the session file has no `messages`"))?
            .clone();
        let model = value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        Ok(Session { model, messages })
    }

    pub fn render_history(&self) -> String {
        self.messages
            .iter()
            .map(|m| {
                format!(
                    "{}: {}",
                    m.get("role").and_then(Value::as_str).unwrap_or("?"),
                    m.get("content").and_then(Value::as_str).unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn delta_text(chunk: &Value) -> Option<&str> {
    chunk
        .pointer("/choices/0/delta/content")
        .and_then(Value::as_str)
}

/// Sends the conversation and prints the reply as it arrives. Ctrl-C ends this reply only:
/// what was received stays in the session and the prompt comes back.
async fn stream_reply(
    client: &litellm_client::Client,
    session: &mut Session,
) -> Result<(), CliError> {
    let request: Request = serde_json::from_value(
        json!({"model": session.model, "messages": session.messages, "stream": true}),
    )
    .map_err(|_| CliError::other("the session cannot be sent as a chat request"))?;
    let mut stream = client.data().chat_stream(&request).await?;
    let mut reply = String::new();
    let mut failure = None;
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\n[cancelled]");
                break;
            }
            next = stream.next() => match next {
                None => {
                    println!();
                    break;
                }
                Some(Ok(chunk)) => {
                    let value = serde_json::to_value(&chunk).unwrap_or(Value::Null);
                    if let Some(text) = delta_text(&value) {
                        print!("{text}");
                        std::io::Write::flush(&mut std::io::stdout())?;
                        reply.push_str(text);
                    }
                }
                Some(Err(error)) => {
                    failure = Some(error);
                    break;
                }
            }
        }
    }
    drop(stream);
    if !reply.is_empty() {
        session.push("assistant", &reply);
    }
    match failure {
        Some(error) => Err(error.into()),
        None => Ok(()),
    }
}

fn read_line(editor: &mut DefaultEditor) -> Result<Option<String>, CliError> {
    match tokio::task::block_in_place(|| editor.readline(PROMPT)) {
        Ok(line) => {
            if !line.trim().is_empty() && editor.add_history_entry(line.as_str()).is_err() {
                eprintln!("litellm: could not record the line in the input history");
            }
            Ok(Some(line))
        }
        // Ctrl-C at the prompt drops the line and asks again; Ctrl-D ends the chat.
        Err(ReadlineError::Interrupted) => Ok(Some(String::new())),
        Err(ReadlineError::Eof) => Ok(None),
        Err(other) => Err(CliError::other(format!("cannot read input: {other}"))),
    }
}

async fn default_model(
    ctx: &Ctx,
    client: &litellm_client::Client,
    chosen: Option<String>,
) -> Result<String, CliError> {
    if let Some(model) = chosen.or_else(|| ctx.profile.default_model.clone()) {
        return Ok(model);
    }
    let models = client.data().models().await?;
    models
        .data
        .first()
        .map(|m| m.id.clone())
        .ok_or_else(|| CliError::usage("the gateway lists no model for this key"))
}

pub async fn run(ctx: &Ctx, args: ChatArgs) -> Result<(), CliError> {
    // The login token cannot call inference: the chat runs on the CLI's own virtual key.
    let admin = ctx.admin_client().await?;
    let key = ensure_integration_key(ctx, &admin, AGENT).await?;
    let client = ctx.client_with_key(key)?;
    let mut session = Session {
        model: default_model(ctx, &client, args.model).await?,
        messages: Vec::new(),
    };
    let mut editor =
        DefaultEditor::new().map_err(|e| CliError::other(format!("no line editor: {e}")))?;
    eprintln!(
        "Chatting with {}. Commands: /model, /save <file>, /load <file>, /history, /clear, /exit.",
        session.model
    );
    while let Some(line) = read_line(&mut editor)? {
        match parse_input(&line) {
            Input::Empty => {}
            Input::Exit => break,
            Input::Message(text) => {
                session.push("user", &text);
                if let Err(error) = stream_reply(&client, &mut session).await {
                    eprintln!("litellm: {error}");
                }
            }
            Input::Model(Some(name)) => {
                session.model = name;
                println!("model: {}", session.model);
            }
            Input::Model(None) => println!("model: {}", session.model),
            Input::Save(file) => report(session.save(&PathBuf::from(file))),
            Input::Load(file) => match Session::load(&PathBuf::from(file)) {
                Ok(loaded) => {
                    if !loaded.model.is_empty() {
                        session.model = loaded.model;
                    }
                    session.messages = loaded.messages;
                    println!("loaded {} messages", session.messages.len());
                }
                Err(error) => eprintln!("litellm: {error}"),
            },
            Input::History => println!("{}", session.render_history()),
            Input::Clear => {
                session.messages.clear();
                println!("cleared");
            }
            Input::Unknown(text) => eprintln!("litellm: unknown command `{text}`"),
        }
    }
    Ok(())
}

fn report(result: Result<(), CliError>) {
    match result {
        Ok(()) => println!("saved"),
        Err(error) => eprintln!("litellm: {error}"),
    }
}
