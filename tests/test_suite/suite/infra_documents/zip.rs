use std::io::Write;

use flate2::Compression;
use flate2::write::DeflateEncoder;
use litellm_infra_documents::ZipInspector;
use litellm_ports::documents::{ArchiveInspector, ZipError, ZipLimits, ZipReport};

use super::body;
use crate::support::bounded;

struct Entry {
    name: String,
    stored: Vec<u8>,
    method: u16,
    crc: u32,
    size: u64,
    mode: Option<u32>,
}

impl Entry {
    fn file(name: &str, data: &[u8]) -> Entry {
        let mut crc = flate2::Crc::new();
        crc.update(data);
        Entry {
            name: name.to_owned(),
            stored: data.to_vec(),
            method: 0,
            crc: crc.sum(),
            size: data.len() as u64,
            mode: None,
        }
    }

    fn deflated(name: &str, data: &[u8]) -> Entry {
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).unwrap();
        Entry {
            stored: encoder.finish().unwrap(),
            method: 8,
            ..Entry::file(name, data)
        }
    }

    fn declared(name: &str, size: u64) -> Entry {
        Entry {
            stored: vec![0xff; 10],
            method: 8,
            size,
            ..Entry::file(name, b"")
        }
    }

    fn mode(mut self, mode: u32) -> Entry {
        self.mode = Some(mode);
        self
    }
}

fn u16le(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn u32le(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn zip_bytes(entries: &[Entry]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut offsets = Vec::new();
    for entry in entries {
        offsets.push(out.len() as u32);
        u32le(&mut out, 0x0403_4b50);
        u16le(&mut out, 20);
        u16le(&mut out, 0);
        u16le(&mut out, entry.method);
        u16le(&mut out, 0);
        u16le(&mut out, 33);
        u32le(&mut out, entry.crc);
        u32le(&mut out, entry.stored.len() as u32);
        u32le(&mut out, entry.size as u32);
        u16le(&mut out, entry.name.len() as u16);
        u16le(&mut out, 0);
        out.extend_from_slice(entry.name.as_bytes());
        out.extend_from_slice(&entry.stored);
    }
    let directory = out.len() as u32;
    for (entry, offset) in entries.iter().zip(&offsets) {
        u32le(&mut out, 0x0201_4b50);
        u16le(&mut out, (3 << 8) | 20);
        u16le(&mut out, 20);
        u16le(&mut out, 0);
        u16le(&mut out, entry.method);
        u16le(&mut out, 0);
        u16le(&mut out, 33);
        u32le(&mut out, entry.crc);
        u32le(&mut out, entry.stored.len() as u32);
        u32le(&mut out, entry.size as u32);
        u16le(&mut out, entry.name.len() as u16);
        u16le(&mut out, 0);
        u16le(&mut out, 0);
        u16le(&mut out, 0);
        u16le(&mut out, 0);
        u32le(&mut out, entry.mode.map_or(0, |mode| mode << 16));
        u32le(&mut out, *offset);
        out.extend_from_slice(entry.name.as_bytes());
    }
    let size = out.len() as u32 - directory;
    u32le(&mut out, 0x0605_4b50);
    u16le(&mut out, 0);
    u16le(&mut out, 0);
    u16le(&mut out, entries.len() as u16);
    u16le(&mut out, entries.len() as u16);
    u32le(&mut out, size);
    u32le(&mut out, directory);
    u16le(&mut out, 0);
    out
}

const MIB: u64 = 1024 * 1024;

fn limits() -> ZipLimits {
    ZipLimits {
        max_archive_bytes: 64 * MIB,
        max_unpacked_bytes: 64 * MIB,
        max_files: 100,
        max_ratio: 100,
        ratio_floor_bytes: MIB,
    }
}

async fn inspect(entries: &[Entry], limits: ZipLimits) -> Result<ZipReport, ZipError> {
    ZipInspector
        .inspect_zip(body(zip_bytes(entries)), limits)
        .await
}

#[tokio::test]
async fn a_plain_archive_is_reported() {
    bounded(async {
        let report = inspect(
            &[
                Entry::file("SKILL.md", b"# skill"),
                Entry::deflated("src/main.txt", b"hello hello hello"),
                Entry::file("src/", b"").mode(0o040_755),
            ],
            limits(),
        )
        .await
        .unwrap();
        assert_eq!(report.files, 2);
        assert_eq!(report.unpacked_bytes, 7 + 17);
        assert!(report.has_skill_md && !report.has_readme);
    })
    .await;
}

#[tokio::test]
async fn zip_bomb_by_total_unpacked_size_is_rejected_before_unpacking_all() {
    bounded(async {
        let tight = ZipLimits {
            max_unpacked_bytes: MIB,
            ratio_floor_bytes: u64::MAX,
            ..limits()
        };
        let zeros = vec![0u8; 2 * MIB as usize];
        assert_eq!(
            inspect(&[Entry::deflated("zeros", &zeros)], tight).await,
            Err(ZipError::UnpackedTooLarge)
        );
        assert_eq!(
            inspect(&[Entry::declared("declared-huge", 10 * MIB)], tight).await,
            Err(ZipError::UnpackedTooLarge),
            "the verdict comes from the directory, the entry is never decompressed"
        );
        let sum = [
            Entry::file("a", &vec![1u8; 700_000]),
            Entry::file("b", &vec![2u8; 700_000]),
        ];
        assert_eq!(inspect(&sum, tight).await, Err(ZipError::UnpackedTooLarge));
    })
    .await;
}

#[tokio::test]
async fn compression_ratio_bomb_is_rejected() {
    bounded(async {
        let zeros = vec![0u8; 4 * MIB as usize];
        assert_eq!(
            inspect(&[Entry::deflated("zeros", &zeros)], limits()).await,
            Err(ZipError::CompressionRatio)
        );
        let small = vec![0u8; 4096];
        assert!(
            inspect(&[Entry::deflated("small-zeros", &small)], limits())
                .await
                .is_ok(),
            "files under the floor are not judged by ratio"
        );
    })
    .await;
}

#[tokio::test]
async fn path_traversal_and_absolute_names_are_rejected() {
    bounded(async {
        for name in [
            "../evil",
            "a/../../b",
            "/etc/passwd",
            "\\windows\\x",
            "C:\\x",
            "a/./b",
            "..\\x",
        ] {
            assert_eq!(
                inspect(&[Entry::file(name, b"x")], limits()).await,
                Err(ZipError::UnsafePath),
                "{name}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn symlink_and_device_entries_are_rejected() {
    bounded(async {
        for mode in [0o120_777, 0o060_644, 0o020_644, 0o010_644, 0o140_644] {
            assert_eq!(
                inspect(&[Entry::file("link", b"target").mode(mode)], limits()).await,
                Err(ZipError::SpecialEntry),
                "{mode:o}"
            );
        }
        assert!(
            inspect(&[Entry::file("ok", b"x").mode(0o100_644)], limits())
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
async fn file_count_over_limit_is_rejected() {
    bounded(async {
        let few = ZipLimits {
            max_files: 2,
            ..limits()
        };
        let three = [
            Entry::file("a", b"1"),
            Entry::file("b", b"2"),
            Entry::file("c", b"3"),
        ];
        assert_eq!(inspect(&three, few).await, Err(ZipError::TooManyFiles));
        assert!(inspect(&three[..2], few).await.is_ok());
    })
    .await;
}

#[tokio::test]
async fn nested_archive_is_rejected() {
    bounded(async {
        for name in [
            "inner.zip",
            "dir/Inner.ZIP",
            "x.tar",
            "y.tar.gz",
            "z.7z",
            "app.jar",
        ] {
            assert_eq!(
                inspect(&[Entry::file(name, b"PK")], limits()).await,
                Err(ZipError::NestedArchive),
                "{name}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn duplicate_paths_are_rejected() {
    bounded(async {
        for names in [["a.txt", "a.txt"], ["a/b.txt", "a//b.txt"]] {
            assert_eq!(
                inspect(
                    &[Entry::file(names[0], b"1"), Entry::file(names[1], b"2")],
                    limits()
                )
                .await,
                Err(ZipError::DuplicatePath),
                "{names:?}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn report_flags_skill_md_and_readme_case_sensitively() {
    bounded(async {
        let both = inspect(
            &[
                Entry::file("SKILL.md", b"s"),
                Entry::file("README.md", b"r"),
            ],
            limits(),
        )
        .await
        .unwrap();
        assert!(both.has_skill_md && both.has_readme);
        let wrapped = inspect(&[Entry::file("pkg/SKILL.md", b"s")], limits())
            .await
            .unwrap();
        assert!(wrapped.has_skill_md);
        for name in [
            "skill.md",
            "Readme.md",
            "README.MD",
            "a/b/SKILL.md",
            "SKILL.md.txt",
        ] {
            let report = inspect(&[Entry::file(name, b"x")], limits()).await.unwrap();
            assert!(!report.has_skill_md && !report.has_readme, "{name}");
        }
    })
    .await;
}

#[tokio::test]
async fn archive_size_cap_and_garbage_are_typed_errors() {
    bounded(async {
        let bytes = zip_bytes(&[Entry::file("a", &vec![7u8; 1000])]);
        let small = ZipLimits {
            max_archive_bytes: 100,
            ..limits()
        };
        assert_eq!(
            ZipInspector.inspect_zip(body(bytes), small).await,
            Err(ZipError::ArchiveTooLarge)
        );
        for garbage in [vec![], vec![0u8; 64], b"PK\x03\x04 not a zip".to_vec()] {
            assert_eq!(
                ZipInspector.inspect_zip(body(garbage), limits()).await,
                Err(ZipError::Malformed)
            );
        }
    })
    .await;
}

async fn read(entries: &[Entry], path: &str, limits: ZipLimits) -> Result<bytes::Bytes, ZipError> {
    ZipInspector
        .read_entry(body(zip_bytes(entries)), path, limits)
        .await
}

#[tokio::test]
async fn an_honest_entry_is_read_in_full() {
    bounded(async {
        let text = b"line one\nline two\n".repeat(100);
        let entries = [
            Entry::deflated("pkg/SKILL.md", &text),
            Entry::file("pkg/raw.txt", b"raw"),
        ];
        assert_eq!(
            read(&entries, "pkg/SKILL.md", limits())
                .await
                .unwrap()
                .as_ref(),
            text.as_slice()
        );
        assert_eq!(
            read(&entries, "pkg/raw.txt", limits())
                .await
                .unwrap()
                .as_ref(),
            b"raw"
        );
        assert_eq!(
            read(&entries, "pkg/none.txt", limits()).await,
            Err(ZipError::EntryNotFound)
        );
        assert_eq!(
            read(&entries, "../escape", limits()).await,
            Err(ZipError::UnsafePath)
        );
    })
    .await;
}

#[tokio::test]
async fn an_entry_whose_declared_size_lies_is_rejected_by_its_real_size() {
    bounded(async {
        let zeros = vec![0u8; 4 * MIB as usize];
        let smaller = Entry {
            size: 100,
            ..Entry::deflated("lies-small", &zeros)
        };
        assert_eq!(
            read(&[smaller], "lies-small", limits()).await,
            Err(ZipError::SizeMismatch),
            "the real output is cut at the declared size and found to be more"
        );
        let larger = Entry {
            size: 5000,
            ..Entry::deflated("lies-large", b"short")
        };
        assert_eq!(
            read(&[larger], "lies-large", limits()).await,
            Err(ZipError::SizeMismatch)
        );
        let over_cap = Entry {
            size: 2 * MIB,
            ..Entry::deflated("over-cap", b"x")
        };
        let tight = ZipLimits {
            max_unpacked_bytes: MIB,
            ..limits()
        };
        assert_eq!(
            read(&[over_cap], "over-cap", tight).await,
            Err(ZipError::UnpackedTooLarge),
            "a declared size above the cap is refused before anything is decompressed"
        );
        let link = Entry::file("link", b"t").mode(0o120_777);
        assert_eq!(
            read(&[link], "link", limits()).await,
            Err(ZipError::SpecialEntry)
        );
    })
    .await;
}

/// A stored archive of `files`, for the cases of other crates.
pub(crate) fn plain_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let entries: Vec<Entry> = files
        .iter()
        .map(|(name, data)| Entry::file(name, data))
        .collect();
    zip_bytes(&entries)
}
