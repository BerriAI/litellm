//! Read-only checks that the rows already in a table can take a btree index. PostgreSQL refuses an index whose
//! entry for some row does not fit in a third of a page (2704 bytes on the default 8 KB page, every indexed column
//! counted), so the check counts those rows before the build and names them instead of letting the build fail.

use std::time::Duration;

use tokio::time::Instant;

use crate::{
    Connector, Error, LedgerFault, Session, SqlState,
    conn::{self, Conn, Fault},
    ledger::fields,
    session::identifier,
};

/// The variable a host reads the scan timeout from, named in the report when a scan runs out of time.
pub const DATA_CHECK_TIMEOUT_VARIABLE: &str = "LITELLM_MIGRATION_DATA_CHECK_TIMEOUT";
pub const DEFAULT_DATA_CHECK_TIMEOUT: Duration = Duration::from_secs(600);

const REFUSAL: &str = "Existing rows would make a pending schema change fail:";
const SOURCE: &str = "request-log index";
const DEFAULT_BLOCK_SIZE: u64 = 8192;
const INDEX_TUPLE_HEADER_BYTES: u64 = 8;
const NULL_BITMAP_BYTES: u64 = 8;
const VARLENA_HEADER_BYTES: i64 = 4;
const SHORT_VARLENA_MAX_BYTES: u64 = 126;
const PAGE_HEADER_WITH_THREE_LINE_POINTERS_BYTES: u64 = 40;
const BTREE_PAGE_OPAQUE_BYTES: u64 = 16;
const HEAP_TID_BYTES: u64 = 8;
const OCTET_LENGTH_TYPES: [&str; 5] = ["text", "varchar", "bpchar", "bytea", "name"];
const CONNECT_ALLOWANCE: Duration = Duration::from_secs(60);

/// An index a build is about to create over `columns` of `schema.table`.
#[derive(Clone, Copy, Debug)]
pub struct IndexCheck<'a> {
    pub schema: &'a str,
    pub table: &'a str,
    pub index: &'a str,
    pub columns: &'a [String],
}

/// Rows that would make the build fail, or a scan that ran out of time and so proves nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    Blocked { rows: u64, detail: String },
    CouldNotVerify { timeout: Duration },
}

/// One column as `pg_attribute` and `pg_type` describe it: `length` is `attlen` (-1 for a variable-length value),
/// `align` is `attalign` (c, s, i or d), `typmod` is `atttypmod`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ColumnType {
    type_name: String,
    length: i64,
    align: char,
    typmod: i64,
}

impl ColumnType {
    fn is_variable_length(&self) -> bool {
        self.length == -1
    }

    /// Whether one value alone can push an entry past the limit: no declared cap, or a cap above the limit.
    fn can_overflow_btree(&self) -> bool {
        let limit = i64::try_from(btree_max_entry_bytes(DEFAULT_BLOCK_SIZE)).unwrap_or(i64::MAX);
        self.is_variable_length()
            && (self.typmod == -1 || (self.typmod - VARLENA_HEADER_BYTES) * 4 > limit)
    }
}

/// `BTMaxItemSize` from nbtree.h for btree version 4: a third of the page left after the page header, three line
/// pointers and the btree opaque area, rounded down to 8, minus the heap TID a pivot tuple carries.
pub fn btree_max_entry_bytes(block_size: u64) -> u64 {
    let usable = block_size - PAGE_HEADER_WITH_THREE_LINE_POINTERS_BYTES - BTREE_PAGE_OPAQUE_BYTES;
    (usable / 3) / 8 * 8 - HEAP_TID_BYTES
}

fn alignment(align: char) -> u64 {
    match align {
        'c' => 1,
        's' => 2,
        'i' => 4,
        _ => 8,
    }
}

fn aligned(offset: &str, align: char) -> String {
    let unit = alignment(align);
    format!("(({offset} + {}) / {unit}) * {unit}", unit - 1)
}

/// The bytes a value takes in the entry: its length, or its stored size when PostgreSQL compressed it, since
/// `index_form_tuple` keeps the compressed bytes.
fn value_bytes(column: &ColumnType, name: &str) -> String {
    let length = match OCTET_LENGTH_TYPES.contains(&column.type_name.as_str()) {
        true => format!("octet_length({name})"),
        false => format!("octet_length({name}::text)"),
    };
    format!("least({length}, pg_column_size({name}))")
}

/// Where the value ends when laid down from `offset` as `index_form_tuple` does: NULL takes no room, a fixed-length
/// value is aligned to its type, a variable-length value of up to 126 bytes gets a 1-byte header and no alignment,
/// a longer one a 4-byte header.
fn value_end(column: &ColumnType, name: &str, offset: &str) -> String {
    let placed = match column.is_variable_length() {
        false => format!("{} + {}", aligned(offset, column.align), column.length),
        true => {
            let length = value_bytes(column, name);
            format!(
                "CASE WHEN {length} <= {SHORT_VARLENA_MAX_BYTES} THEN {offset} + 1 + {length} \
                 ELSE {} + {VARLENA_HEADER_BYTES} + {length} END",
                aligned(offset, column.align)
            )
        }
    };
    format!("CASE WHEN {name} IS NULL THEN {offset} ELSE {placed} END")
}

/// count(*) and the largest entry over the rows whose entry would not fit, then the longest value of each
/// variable-length column: an 8-byte tuple header, 8 more for the null bitmap when a column is NULL, each value
/// laid down in index order, the total rounded up to 8.
pub(crate) fn entry_size_query(
    check: &IndexCheck<'_>,
    types: &[ColumnType],
    limit_bytes: u64,
) -> String {
    let names: Vec<String> = check
        .columns
        .iter()
        .map(|column| identifier(column))
        .collect();
    let any_null = names
        .iter()
        .map(|name| format!("{name} IS NULL"))
        .collect::<Vec<_>>()
        .join(" OR ");
    let offset = |position: usize| identifier(&format!("off{position}"));
    let innermost = format!(
        "SELECT {}, {INDEX_TUPLE_HEADER_BYTES} + CASE WHEN {any_null} THEN {NULL_BITMAP_BYTES} ELSE 0 END \
         AS {} FROM {}.{}",
        names.join(", "),
        offset(0),
        identifier(check.schema),
        identifier(check.table)
    );
    let laid_out =
        names
            .iter()
            .zip(types)
            .enumerate()
            .fold(innermost, |inner, (position, (name, column))| {
                format!(
                    "SELECT *, {} AS {} FROM ({inner}) AS {}",
                    value_end(column, name, &offset(position)),
                    offset(position + 1),
                    identifier(&format!("s{position}"))
                )
            });
    let entry = aligned(&offset(types.len()), 'd');
    let longest: String = names
        .iter()
        .zip(types)
        .filter(|(_, column)| column.is_variable_length())
        .map(|(name, column)| format!(", max({})::text", value_bytes(column, name)))
        .collect();
    format!(
        "SELECT count(*)::text, max({entry})::text{longest} FROM ({laid_out}) AS entries \
         WHERE {entry} > {limit_bytes}"
    )
}

fn too_long_detail(
    check: &IndexCheck<'_>,
    types: &[ColumnType],
    largest: &str,
    longest: &[Option<String>],
    limit_bytes: u64,
) -> String {
    let variable = check
        .columns
        .iter()
        .zip(types)
        .filter(|(_, column)| column.is_variable_length())
        .map(|(name, _)| name);
    let described = variable
        .zip(longest)
        .filter_map(|(name, length)| {
            length
                .as_ref()
                .map(|length| format!("{name} up to {length} bytes"))
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("with an index entry over {limit_bytes} bytes, largest {largest} bytes ({described})")
}

/// The operator-facing refusal for one index's finding.
pub fn report(check: &IndexCheck<'_>, finding: &Finding) -> String {
    let columns = check.columns.join(", ");
    let place = match check.columns.is_empty() {
        true => format!("\"{}\"", check.table),
        false => format!("\"{}\".{columns}", check.table),
    };
    let statement = format!("CREATE INDEX \"{}\"", check.index);
    let block = match finding {
        Finding::CouldNotVerify { timeout } => format!(
            "  {place}: could not be checked within {} s, refusing rather than guessing\n    blocks: {statement} \
             ({SOURCE})\n    raise {DATA_CHECK_TIMEOUT_VARIABLE} to give the scan more time",
            timeout.as_secs_f64()
        ),
        Finding::Blocked { rows, detail } => format!(
            "  {place}: {rows} row(s) {detail}\n    blocks: {statement} ({SOURCE})\n    fix:    Shorten or hash \
             the long \"{}\" ({columns}) values so every row's index entry fits.",
            check.table
        ),
    };
    format!(
        "{REFUSAL}\n{block}\nNo index was built. Fix the rows and the next index build picks it up."
    )
}

async fn column_type<S: Session>(
    conn: &mut Conn<S>,
    check: &IndexCheck<'_>,
    column: &str,
) -> Result<Option<ColumnType>, Error> {
    let rows = conn
        .query(
            "SELECT t.typname::text, a.attlen::text, a.attalign::text, a.atttypmod::text FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_type t ON t.oid = a.atttypid
            WHERE n.nspname = $1::text AND c.relname = $2::text AND a.attname = $3::text AND a.attnum > 0
            AND NOT a.attisdropped",
            &[Some(check.schema), Some(check.table), Some(column)],
        )
        .await?;
    let Some(row) = rows.into_iter().next() else {
        return Ok(None);
    };
    let [type_name, length, align, typmod] = fields(row)?;
    let number = |text: String| text.parse::<i64>().map_err(|_| LedgerFault::MalformedRow);
    Ok(Some(ColumnType {
        type_name,
        length: number(length)?,
        align: align.chars().next().unwrap_or('d'),
        typmod: number(typmod)?,
    }))
}

/// The column types when the check has something to count, `None` when the table or a column is not there yet,
/// the index is already valid, or no column can overflow an entry.
async fn applicable<S: Session>(
    conn: &mut Conn<S>,
    check: &IndexCheck<'_>,
) -> Result<Option<Vec<ColumnType>>, Error> {
    let table_exists = conn
        .exists(
            "SELECT ''::text FROM information_schema.tables WHERE table_schema = $1::text AND table_name = $2::text",
            &[Some(check.schema), Some(check.table)],
        )
        .await?;
    if !table_exists {
        return Ok(None);
    }
    let index_valid = conn
        .exists(
            "SELECT ''::text FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid
            JOIN pg_namespace n ON n.oid = i.relnamespace
            WHERE n.nspname = $1::text AND i.relname = $2::text AND x.indisvalid",
            &[Some(check.schema), Some(check.index)],
        )
        .await?;
    if index_valid {
        return Ok(None);
    }
    let mut types = Vec::with_capacity(check.columns.len());
    for column in check.columns {
        match column_type(conn, check, column).await? {
            Some(found) => types.push(found),
            None => return Ok(None),
        }
    }
    Ok(types
        .iter()
        .any(ColumnType::can_overflow_btree)
        .then_some(types))
}

async fn scan<S: Session>(
    conn: &mut Conn<S>,
    check: &IndexCheck<'_>,
    timeout: Duration,
) -> Result<Option<Finding>, Error> {
    let Some(types) = applicable(conn, check).await? else {
        return Ok(None);
    };
    let block_size = conn
        .scalar("SELECT current_setting('block_size')", &[])
        .await?
        .and_then(|size| size.parse().ok())
        .unwrap_or(DEFAULT_BLOCK_SIZE);
    let limit_bytes = btree_max_entry_bytes(block_size);
    let rows = match conn
        .query(&entry_size_query(check, &types, limit_bytes), &[])
        .await
    {
        Ok(rows) => rows,
        Err(Fault::Db(error)) if error.sqlstate == Some(SqlState::QueryCanceled) => {
            return Ok(Some(Finding::CouldNotVerify { timeout }));
        }
        Err(fault) => return Err(fault.into()),
    };
    let Some(row) = rows.into_iter().next() else {
        return Err(LedgerFault::MalformedRow.into());
    };
    let mut values = row.into_iter();
    let count = values
        .next()
        .flatten()
        .and_then(|count| count.parse::<u64>().ok())
        .ok_or(LedgerFault::MalformedRow)?;
    if count == 0 {
        return Ok(None);
    }
    let largest = values.next().flatten().unwrap_or_default();
    let longest: Vec<Option<String>> = values.collect();
    Ok(Some(Finding::Blocked {
        rows: count,
        detail: too_long_detail(check, &types, &largest, &longest, limit_bytes),
    }))
}

/// Counts, read-only and within `timeout`, the rows whose entry would not fit the index. Never writes and never
/// takes a table lock. A scan that times out is a finding, not a pass.
pub async fn check_index<C: Connector>(
    connector: &C,
    check: &IndexCheck<'_>,
    timeout: Duration,
) -> Result<Option<Finding>, Error> {
    let deadline = Instant::now() + timeout + CONNECT_ALLOWANCE;
    let mut conn = conn::open(deadline, connector.coordinator()).await?;
    conn.batch(&format!(
        "BEGIN READ ONLY; SET LOCAL statement_timeout = {}",
        timeout.as_millis().max(1)
    ))
    .await?;
    let found = scan(&mut conn, check, timeout).await;
    conn.clean_up_soon();
    conn.batch("ROLLBACK").await?;
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn columns(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn text() -> ColumnType {
        ColumnType {
            type_name: "text".into(),
            length: -1,
            align: 'i',
            typmod: -1,
        }
    }

    fn timestamp() -> ColumnType {
        ColumnType {
            type_name: "timestamp".into(),
            length: 8,
            align: 'd',
            typmod: 3,
        }
    }

    fn varchar(cap: i64) -> ColumnType {
        ColumnType {
            type_name: "varchar".into(),
            length: -1,
            align: 'i',
            typmod: cap + VARLENA_HEADER_BYTES,
        }
    }

    #[rstest]
    #[case::default_page(8192, 2704)]
    #[case::large_page(32768, 10896)]
    fn the_entry_limit_is_the_number_in_postgres_error(
        #[case] block_size: u64,
        #[case] limit: u64,
    ) {
        assert_eq!(btree_max_entry_bytes(block_size), limit);
    }

    #[rstest]
    #[case::char('c', 1)]
    #[case::short('s', 2)]
    #[case::int('i', 4)]
    #[case::double('d', 8)]
    fn each_pg_type_alignment_is_its_byte_boundary(#[case] align: char, #[case] bytes: u64) {
        assert_eq!(alignment(align), bytes);
    }

    #[rstest]
    #[case::uncapped_text(text(), true)]
    #[case::fixed_width(timestamp(), false)]
    #[case::short_cap(varchar(255), false)]
    #[case::cap_filling_the_limit_exactly(varchar(676), false)]
    #[case::cap_one_character_over_the_limit(varchar(677), true)]
    #[case::cap_over_the_limit(varchar(700), true)]
    fn only_variable_length_columns_without_a_small_cap_can_overflow(
        #[case] column: ColumnType,
        #[case] overflows: bool,
    ) {
        assert_eq!(column.can_overflow_btree(), overflows);
    }

    #[rstest]
    fn a_compressed_value_is_sized_as_stored_never_by_its_length_alone() {
        let names = columns(&["api_key", "startTime"]);
        let check = IndexCheck {
            schema: "public",
            table: "LiteLLM_SpendLogs",
            index: "LiteLLM_SpendLogs_api_key_startTime_idx",
            columns: &names,
        };
        let query = entry_size_query(&check, &[text(), timestamp()], 2704);
        let stored = r#"least(octet_length("api_key"), pg_column_size("api_key"))"#;
        assert!(query.contains(stored), "{query}");
        assert!(
            !query
                .replace(stored, "")
                .contains(r#"octet_length("api_key")"#),
            "{query}"
        );
    }

    fn api_key_check(names: &[String]) -> IndexCheck<'_> {
        IndexCheck {
            schema: "public",
            table: "LiteLLM_SpendLogs",
            index: "LiteLLM_SpendLogs_api_key_startTime_idx",
            columns: names,
        }
    }

    #[rstest]
    fn the_report_names_the_rows_the_statement_and_the_fix() {
        let names = columns(&["api_key", "startTime"]);
        let text = report(
            &api_key_check(&names),
            &Finding::Blocked {
                rows: 2,
                detail: "with an index entry over 2704 bytes, largest 3232 bytes (api_key up to 3207 bytes)".into(),
            },
        );
        assert_eq!(
            text,
            "Existing rows would make a pending schema change fail:\n  \"LiteLLM_SpendLogs\".api_key, startTime: 2 \
             row(s) with an index entry over 2704 bytes, largest 3232 bytes (api_key up to 3207 bytes)\n    blocks: \
             CREATE INDEX \"LiteLLM_SpendLogs_api_key_startTime_idx\" (request-log index)\n    fix:    Shorten or \
             hash the long \"LiteLLM_SpendLogs\" (api_key, startTime) values so every row's index entry fits.\nNo \
             index was built. Fix the rows and the next index build picks it up."
        );
    }

    #[rstest]
    #[case::whole_seconds(Duration::from_secs(600), "within 600 s")]
    #[case::fraction(Duration::from_millis(10), "within 0.01 s")]
    fn a_scan_that_timed_out_is_unverified_and_names_the_knob(
        #[case] timeout: Duration,
        #[case] within: &str,
    ) {
        let names = columns(&["api_key", "startTime"]);
        let text = report(&api_key_check(&names), &Finding::CouldNotVerify { timeout });
        assert!(
            text.contains(&format!(
                "could not be checked {within}, refusing rather than guessing"
            )),
            "{text}"
        );
        assert!(text.contains(DATA_CHECK_TIMEOUT_VARIABLE), "{text}");
    }

    #[rstest]
    fn the_detail_lists_only_the_variable_length_columns_that_have_a_value() {
        let names = columns(&["s", "t", "k"]);
        let check = IndexCheck {
            schema: "public",
            table: "probe",
            index: "probe_idx",
            columns: &names,
        };
        let detail = too_long_detail(
            &check,
            &[text(), timestamp(), text()],
            "2712",
            &[None, Some("2685".into())],
            2704,
        );
        assert_eq!(
            detail,
            "with an index entry over 2704 bytes, largest 2712 bytes (k up to 2685 bytes)"
        );
    }
}
