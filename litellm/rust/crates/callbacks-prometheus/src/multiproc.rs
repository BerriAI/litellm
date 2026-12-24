//! The files `prometheus_client` keeps in `PROMETHEUS_MULTIPROC_DIR` (its `mmap_dict.py`), so a
//! Rust process writes its series where `MultiProcessCollector` merges them with the Python
//! workers'.
//!
//! Each process owns one file per metric type, `{type}_{pid}.db`, or `gauge_{mode}_{pid}.db` for
//! a gauge. A file is mapped whole and starts as 64 KiB, doubling when an entry does not fit. Its
//! first 4 bytes hold how many bytes are used, then 4 bytes of padding. Each entry is a 4 byte
//! key length, the UTF-8 key padded with spaces to 8 byte alignment (always at least one space),
//! then the value and a timestamp as two 8 byte floats. Integers and floats are in native byte
//! order, as Python's `struct` writes them. The key is `json.dumps([metric, sample, labels,
//! help], sort_keys=True)`, so it is written as `json.dumps` writes it: the collector reads it
//! back as JSON, but the writer finds its entries by the exact text. Readers scan without a lock,
//! so a new entry is written before the used count that covers it.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
};

use litellm_python_compat::json::write_string;
use memmap2::MmapMut;

use crate::store::{GaugeMode, Kind};

const INITIAL_SIZE: u64 = 1 << 16;
const HEADER: usize = 8;

/// One sample's key, built once for each series that writes it.
pub struct Key(String);

impl Key {
    /// `mmap_key(metric_name, name, labelnames, labelvalues, help_text)`.
    pub fn new(metric: &str, sample: &str, labels: &[(&str, &str)], help: &str) -> Self {
        let mut sorted = labels.to_vec();
        sorted.sort_by(|left, right| left.0.cmp(right.0));
        sorted.dedup_by(|later, earlier| later.0 == earlier.0);
        let mut text = String::from("[");
        write_string(&mut text, metric);
        text.push_str(", ");
        write_string(&mut text, sample);
        text.push_str(", {");
        for (index, (name, value)) in sorted.iter().enumerate() {
            if index > 0 {
                text.push_str(", ");
            }
            write_string(&mut text, name);
            text.push_str(": ");
            write_string(&mut text, value);
        }
        text.push_str("}, ");
        write_string(&mut text, help);
        text.push(']');
        Self(text)
    }

    /// The key's `json.dumps` text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The file name prefix `MmapedValue` gives a metric type.
pub fn prefix(kind: Kind, mode: GaugeMode) -> String {
    let kind: &'static str = kind.into();
    match kind {
        "gauge" => format!("gauge_{}", <&'static str>::from(mode)),
        kind => kind.to_owned(),
    }
}

/// One `.db` file, mapped for writing.
struct Mapped {
    file: File,
    map: MmapMut,
    used: usize,
    positions: HashMap<String, usize>,
}

fn used_of(map: &[u8]) -> usize {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&map[..4]);
    usize::try_from(i32::from_ne_bytes(bytes)).unwrap_or(0)
}

fn write_used(map: &mut [u8], used: usize) {
    let used = i32::try_from(used).unwrap_or(i32::MAX);
    map[..4].copy_from_slice(&used.to_ne_bytes());
}

fn corrupted_error(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{} is corrupted", path.display()),
    )
}

fn padded_len(key_len: usize) -> usize {
    key_len + (8 - (key_len + 4) % 8)
}

impl Mapped {
    fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(false)
            .create(true)
            .open(path)?;
        if file.metadata()?.len() == 0 {
            file.set_len(INITIAL_SIZE)?;
        }
        // SAFETY: the file is this process's own, as `prometheus_client` names it by pid, and
        // other processes only read it, so no one else changes the mapped bytes under us.
        let mut map = unsafe { MmapMut::map_mut(&file)? };
        let mut used = used_of(&map);
        let mut positions = HashMap::new();
        if used == 0 {
            used = HEADER;
            write_used(&mut map, used);
        } else {
            let mut pos = HEADER;
            while pos < used {
                let mut length = [0u8; 4];
                length.copy_from_slice(map.get(pos..pos + 4).ok_or_else(|| corrupted_error(path))?);
                let length = usize::try_from(i32::from_ne_bytes(length))
                    .map_err(|_| corrupted_error(path))?;
                if pos + length > used {
                    return Err(corrupted_error(path));
                }
                let key = map
                    .get(pos + 4..pos + 4 + length)
                    .and_then(|key| std::str::from_utf8(key).ok())
                    .ok_or_else(|| corrupted_error(path))?
                    .to_owned();
                pos += 4 + padded_len(length);
                positions.insert(key, pos);
                pos += 16;
            }
        }
        Ok(Self {
            file,
            map,
            used,
            positions,
        })
    }

    fn position(&mut self, key: &str) -> io::Result<usize> {
        if let Some(pos) = self.positions.get(key) {
            return Ok(*pos);
        }
        let padded = padded_len(key.len());
        let entry = 4 + padded + 16;
        while self.used + entry > self.map.len() {
            let grown = u64::try_from(self.map.len() * 2).unwrap_or(u64::MAX);
            self.map.flush_async()?;
            self.file.set_len(grown)?;
            // SAFETY: as in `open`, and the old map is dropped by this assignment.
            self.map = unsafe { MmapMut::map_mut(&self.file)? };
        }
        let start = self.used;
        let length = i32::try_from(key.len()).unwrap_or(i32::MAX);
        self.map[start..start + 4].copy_from_slice(&length.to_ne_bytes());
        self.map[start + 4..start + 4 + key.len()].copy_from_slice(key.as_bytes());
        self.map[start + 4 + key.len()..start + 4 + padded].fill(b' ');
        self.map[start + 4 + padded..start + entry].fill(0);
        self.used += entry;
        write_used(&mut self.map, self.used);
        let pos = self.used - 16;
        self.positions.insert(key.to_owned(), pos);
        Ok(pos)
    }

    fn read(&mut self, key: &str) -> io::Result<(f64, f64)> {
        let pos = self.position(key)?;
        let mut value = [0u8; 8];
        let mut timestamp = [0u8; 8];
        value.copy_from_slice(&self.map[pos..pos + 8]);
        timestamp.copy_from_slice(&self.map[pos + 8..pos + 16]);
        Ok((f64::from_ne_bytes(value), f64::from_ne_bytes(timestamp)))
    }

    fn write(&mut self, key: &str, value: f64, timestamp: f64) -> io::Result<()> {
        let pos = self.position(key)?;
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&value.to_ne_bytes());
        bytes[8..].copy_from_slice(&timestamp.to_ne_bytes());
        self.map[pos..pos + 16].copy_from_slice(&bytes);
        Ok(())
    }
}

/// This process's files in one multiprocess directory, opened as a series first needs them.
pub struct Files {
    directory: PathBuf,
    pid: u32,
    open: HashMap<String, Mapped>,
}

impl Files {
    /// The files process `pid` writes in `directory`, none opened yet.
    pub fn new(directory: impl Into<PathBuf>, pid: u32) -> Self {
        Self {
            directory: directory.into(),
            pid,
            open: HashMap::new(),
        }
    }

    fn get_or_open(&mut self, prefix: &str) -> io::Result<&mut Mapped> {
        if !self.open.contains_key(prefix) {
            let path = self.directory.join(format!("{prefix}_{}.db", self.pid));
            self.open.insert(prefix.to_owned(), Mapped::open(&path)?);
        }
        self.open
            .get_mut(prefix)
            .ok_or_else(|| io::Error::other("file was just opened"))
    }

    /// The value and timestamp under `key`, adding the entry at zero as `read_value` does.
    pub fn read(&mut self, prefix: &str, key: &Key) -> io::Result<(f64, f64)> {
        self.get_or_open(prefix)?.read(key.as_str())
    }

    /// Writes `value` and `timestamp` under `key`, adding the entry if it is new.
    pub fn write(&mut self, prefix: &str, key: &Key, value: f64, timestamp: f64) -> io::Result<()> {
        self.get_or_open(prefix)?
            .write(key.as_str(), value, timestamp)
    }
}

impl Drop for Files {
    /// `mark_process_dead` for this process: its `live*` gauges leave the merge with it.
    fn drop(&mut self) {
        for mode in <GaugeMode as strum::VariantArray>::VARIANTS {
            let prefix = prefix(Kind::Gauge, *mode);
            if prefix.starts_with("gauge_live") {
                let _ =
                    std::fs::remove_file(self.directory.join(format!("{prefix}_{}.db", self.pid)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::no_labels(&[], "[\"m\", \"m_total\", {}, \"help\"]")]
    #[case::sorted(&[("b", "2"), ("a", "1")], "[\"m\", \"m_total\", {\"a\": \"1\", \"b\": \"2\"}, \"help\"]")]
    #[case::escaped(&[("a", "caf\u{e9} \"x\"\n")], "[\"m\", \"m_total\", {\"a\": \"caf\\u00e9 \\\"x\\\"\\n\"}, \"help\"]")]
    fn a_key_is_the_text_json_dumps_writes(
        #[case] labels: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        assert_eq!(Key::new("m", "m_total", labels, "help").as_str(), expected);
    }

    #[rstest]
    #[case::counter(Kind::Counter, GaugeMode::All, "counter")]
    #[case::histogram(Kind::Histogram, GaugeMode::All, "histogram")]
    #[case::gauge(Kind::Gauge, GaugeMode::All, "gauge_all")]
    #[case::live_gauge(Kind::Gauge, GaugeMode::LiveMostRecent, "gauge_livemostrecent")]
    fn a_file_is_named_by_type_and_gauge_mode(
        #[case] kind: Kind,
        #[case] mode: GaugeMode,
        #[case] expected: &str,
    ) {
        assert_eq!(prefix(kind, mode), expected);
    }

    #[rstest]
    fn a_reopened_file_finds_its_entries_and_grows_past_its_first_size() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("{error}"));
        let keys: Vec<Key> = (0..2000)
            .map(|index| Key::new("m", "m_total", &[("i", &index.to_string())], "help"))
            .collect();
        {
            let mut files = Files::new(directory.path(), 7);
            for (index, key) in keys.iter().enumerate() {
                files
                    .write("counter", key, index as f64, 0.0)
                    .unwrap_or_else(|error| panic!("{error}"));
            }
        }
        let path = directory.path().join("counter_7.db");
        assert!(std::fs::metadata(&path).map_or(0, |meta| meta.len()) > INITIAL_SIZE);
        let mut files = Files::new(directory.path(), 7);
        assert_eq!(
            files
                .read("counter", &keys[1999])
                .unwrap_or_else(|error| panic!("{error}")),
            (1999.0, 0.0)
        );
    }

    #[rstest]
    fn dropping_the_files_removes_only_the_live_gauges() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("{error}"));
        let key = Key::new("g", "g", &[], "help");
        {
            let mut files = Files::new(directory.path(), 7);
            for prefix in ["gauge_all", "gauge_livesum", "counter"] {
                files
                    .write(prefix, &key, 1.0, 0.0)
                    .unwrap_or_else(|error| panic!("{error}"));
            }
        }
        let mut left: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap_or_else(|error| panic!("{error}"))
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .collect();
        left.sort();
        assert_eq!(left, vec!["counter_7.db", "gauge_all_7.db"]);
    }
}
