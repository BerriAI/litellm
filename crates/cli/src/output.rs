use std::io::{self, IsTerminal, Write};

use clap::ValueEnum;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Table,
    Json,
}

impl OutputFormat {
    /// `table` on a terminal, `json` otherwise, unless the user chose.
    pub fn resolve(chosen: Option<OutputFormat>, stdout_is_terminal: bool) -> OutputFormat {
        chosen.unwrap_or(if stdout_is_terminal {
            OutputFormat::Table
        } else {
            OutputFormat::Json
        })
    }

    pub fn for_stdout(chosen: Option<OutputFormat>) -> OutputFormat {
        OutputFormat::resolve(chosen, io::stdout().is_terminal())
    }
}

fn cell(value: &Value) -> String {
    match value {
        Value::Null => "-".to_owned(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The rows of a list answer: the `items` of a page, or the array itself.
fn rows(value: &Value) -> Option<&Vec<Value>> {
    value
        .as_array()
        .or_else(|| value.get("items").and_then(Value::as_array))
}

/// Writes `value`. JSON is the gateway's answer unchanged; a table shows scalar columns.
pub fn render(format: OutputFormat, value: &Value, out: &mut dyn Write) -> io::Result<()> {
    match format {
        OutputFormat::Json => writeln!(out, "{}", serde_json::to_string_pretty(value)?),
        OutputFormat::Table => render_table(value, out),
    }
}

fn render_table(value: &Value, out: &mut dyn Write) -> io::Result<()> {
    if let Some(items) = rows(value) {
        let mut columns: Vec<&str> = Vec::new();
        for item in items {
            for (key, field) in item.as_object().into_iter().flatten() {
                if !field.is_object() && !field.is_array() && !columns.contains(&key.as_str()) {
                    columns.push(key);
                }
            }
        }
        let table: Vec<Vec<String>> = items
            .iter()
            .map(|item| {
                columns
                    .iter()
                    .map(|c| item.get(*c).map_or_else(|| "-".to_owned(), cell))
                    .collect()
            })
            .collect();
        let widths: Vec<usize> = columns
            .iter()
            .enumerate()
            .map(|(i, name)| {
                table
                    .iter()
                    .filter_map(|row| row.get(i))
                    .map(|c| c.chars().count())
                    .chain(std::iter::once(name.chars().count()))
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let line = |cells: Vec<&str>, out: &mut dyn Write| -> io::Result<()> {
            let padded: Vec<String> = cells
                .iter()
                .zip(&widths)
                .map(|(c, w)| format!("{c:<w$}"))
                .collect();
            writeln!(out, "{}", padded.join("  ").trim_end())
        };
        line(columns.clone(), out)?;
        for row in &table {
            line(row.iter().map(String::as_str).collect(), out)?;
        }
        return Ok(());
    }
    match value.as_object() {
        Some(object) => {
            let width = object.keys().map(|k| k.chars().count()).max().unwrap_or(0);
            for (key, field) in object {
                writeln!(out, "{key:<width$}  {}", cell(field))?;
            }
            Ok(())
        }
        None => writeln!(out, "{}", cell(value)),
    }
}
