//! Encoders of the asynchronous spend exports (design §8.11 exports; plan P10 Task 25): rollup
//! rows as CSV (RFC 4180) or parquet (`Decimal128(38, 18)` costs), cut into gzip members of a
//! bounded raw size. The members of one export, concatenated in order, are one valid gzip stream
//! of the whole file, and each is far below the 8 MiB the chunk table accepts.

use std::io::{self, Write};
use std::mem;
use std::sync::{Arc, Mutex, PoisonError};

use arrow_array::{ArrayRef, Decimal128Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use flate2::Compression;
use flate2::write::GzEncoder;
use litellm_ports::spend_exports::{
    ExportEncodeError, ExportEncoder, ExportEncoders, ExportFormat, ExportRow, MAX_CHUNK_BYTES,
};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

use crate::focus::{DECIMAL_PRECISION, DECIMAL_SCALE, scaled};

/// Raw bytes per gzip member: gzip never grows its input by more than a fraction of a percent,
/// so a member stays far below [`MAX_CHUNK_BYTES`].
pub const RAW_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const PARQUET_ROW_GROUP_ROWS: usize = 50_000;
const COLUMNS: [&str; 13] = [
    "org_id",
    "team_id",
    "day",
    "resource_kind",
    "resource_id",
    "provider",
    "cost",
    "metered_only_cost",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "requests",
];

fn gzip(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    encoder.finish()
}

fn failed(error: impl std::fmt::Display) -> ExportEncodeError {
    ExportEncodeError(error.to_string())
}

/// Raw bytes waiting for a member and the members already made.
#[derive(Default)]
struct Pending {
    raw: Vec<u8>,
    done: Vec<Vec<u8>>,
}

impl Pending {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.raw.extend_from_slice(data);
        while self.raw.len() >= RAW_CHUNK_BYTES {
            let rest = self.raw.split_off(RAW_CHUNK_BYTES);
            let full = mem::replace(&mut self.raw, rest);
            self.done.push(gzip(&full)?);
        }
        Ok(())
    }

    fn seal(&mut self) -> io::Result<()> {
        if !self.raw.is_empty() {
            let rest = mem::take(&mut self.raw);
            self.done.push(gzip(&rest)?);
        }
        Ok(())
    }
}

/// The write side shared by an encoder and the file writer it owns.
#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Pending>>);

impl Sink {
    fn with<T>(&self, f: impl FnOnce(&mut Pending) -> io::Result<T>) -> io::Result<T> {
        let mut pending = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut pending)
    }

    fn take_done(&self) -> Result<Vec<Vec<u8>>, ExportEncodeError> {
        self.with(|p| Ok(mem::take(&mut p.done))).map_err(failed)
    }

    fn seal_and_take(&self) -> Result<Vec<Vec<u8>>, ExportEncodeError> {
        self.with(|p| {
            p.seal()?;
            Ok(mem::take(&mut p.done))
        })
        .map_err(failed)
    }
}

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.with(|p| p.append(buf))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A CSV field: quoted when it holds a comma, a quote or a line break.
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

struct CsvEncoder {
    sink: Sink,
    header_written: bool,
}

impl CsvEncoder {
    fn header(&mut self) -> Result<(), ExportEncodeError> {
        if !self.header_written {
            self.header_written = true;
            let line = format!("{}\r\n", COLUMNS.join(","));
            self.sink
                .with(|p| p.append(line.as_bytes()))
                .map_err(failed)?;
        }
        Ok(())
    }
}

impl ExportEncoder for CsvEncoder {
    fn push(&mut self, rows: &[ExportRow]) -> Result<Vec<Vec<u8>>, ExportEncodeError> {
        self.header()?;
        let mut text = String::new();
        for row in rows {
            let fields = [
                csv_field(&row.org_id),
                csv_field(&row.team_id),
                csv_field(&row.day),
                csv_field(&row.resource_kind),
                csv_field(&row.resource_id),
                csv_field(&row.provider),
                row.cost.amount().to_string(),
                row.metered_only_cost.amount().to_string(),
                row.input_tokens.to_string(),
                row.output_tokens.to_string(),
                row.cache_read_tokens.to_string(),
                row.cache_write_tokens.to_string(),
                row.requests.to_string(),
            ];
            text.push_str(&fields.join(","));
            text.push_str("\r\n");
        }
        self.sink
            .with(|p| p.append(text.as_bytes()))
            .map_err(failed)?;
        self.sink.take_done()
    }

    fn finish(mut self: Box<Self>) -> Result<Vec<Vec<u8>>, ExportEncodeError> {
        self.header()?;
        self.sink.seal_and_take()
    }
}

fn schema() -> Arc<Schema> {
    let string = |name: &str| Field::new(name, DataType::Utf8, false);
    let money = |name: &str| {
        Field::new(
            name,
            DataType::Decimal128(DECIMAL_PRECISION, DECIMAL_SCALE),
            false,
        )
    };
    let int = |name: &str| Field::new(name, DataType::Int64, false);
    Arc::new(Schema::new(vec![
        string("org_id"),
        string("team_id"),
        string("day"),
        string("resource_kind"),
        string("resource_id"),
        string("provider"),
        money("cost"),
        money("metered_only_cost"),
        int("input_tokens"),
        int("output_tokens"),
        int("cache_read_tokens"),
        int("cache_write_tokens"),
        int("requests"),
    ]))
}

struct ParquetEncoder {
    sink: Sink,
    schema: Arc<Schema>,
    writer: ArrowWriter<Sink>,
}

fn strings<'a>(rows: &'a [ExportRow], pick: impl Fn(&'a ExportRow) -> &'a str) -> ArrayRef {
    Arc::new(StringArray::from(rows.iter().map(pick).collect::<Vec<_>>()))
}

fn ints(rows: &[ExportRow], pick: impl Fn(&ExportRow) -> i64) -> ArrayRef {
    Arc::new(Int64Array::from(rows.iter().map(pick).collect::<Vec<_>>()))
}

fn decimals(
    rows: &[ExportRow],
    pick: impl Fn(&ExportRow) -> rust_decimal::Decimal,
) -> Result<ArrayRef, ExportEncodeError> {
    let values = rows
        .iter()
        .map(|row| scaled(pick(row)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(failed)?;
    let array = Decimal128Array::from(values)
        .with_precision_and_scale(DECIMAL_PRECISION, DECIMAL_SCALE)
        .map_err(failed)?;
    Ok(Arc::new(array))
}

impl ExportEncoder for ParquetEncoder {
    fn push(&mut self, rows: &[ExportRow]) -> Result<Vec<Vec<u8>>, ExportEncodeError> {
        if !rows.is_empty() {
            let columns: Vec<ArrayRef> = vec![
                strings(rows, |r| &r.org_id),
                strings(rows, |r| &r.team_id),
                strings(rows, |r| &r.day),
                strings(rows, |r| &r.resource_kind),
                strings(rows, |r| &r.resource_id),
                strings(rows, |r| &r.provider),
                decimals(rows, |r| r.cost.amount())?,
                decimals(rows, |r| r.metered_only_cost.amount())?,
                ints(rows, |r| r.input_tokens),
                ints(rows, |r| r.output_tokens),
                ints(rows, |r| r.cache_read_tokens),
                ints(rows, |r| r.cache_write_tokens),
                ints(rows, |r| r.requests),
            ];
            let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns).map_err(failed)?;
            self.writer.write(&batch).map_err(failed)?;
        }
        self.sink.take_done()
    }

    fn finish(self: Box<Self>) -> Result<Vec<Vec<u8>>, ExportEncodeError> {
        let ParquetEncoder { sink, writer, .. } = *self;
        writer.close().map_err(failed)?;
        sink.seal_and_take()
    }
}

/// The encoders of both export formats.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpendExportEncoders;

impl ExportEncoders for SpendExportEncoders {
    fn encoder(&self, format: ExportFormat) -> Result<Box<dyn ExportEncoder>, ExportEncodeError> {
        let sink = Sink::default();
        match format {
            ExportFormat::Csv => Ok(Box::new(CsvEncoder {
                sink,
                header_written: false,
            })),
            ExportFormat::Parquet => {
                let schema = schema();
                let props = WriterProperties::builder()
                    .set_max_row_group_row_count(Some(PARQUET_ROW_GROUP_ROWS))
                    .build();
                let writer = ArrowWriter::try_new(sink.clone(), Arc::clone(&schema), Some(props))
                    .map_err(failed)?;
                Ok(Box::new(ParquetEncoder {
                    sink,
                    schema,
                    writer,
                }))
            }
        }
    }
}

const _: () = assert!(RAW_CHUNK_BYTES * 2 <= MAX_CHUNK_BYTES);
