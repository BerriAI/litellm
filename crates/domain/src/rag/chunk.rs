//! The recursive character splitter of a RAG ingest, a port of the reference
//! `RecursiveCharacterTextSplitter` (`litellm/rag/text_splitters`). Lengths and slices count
//! characters, as the reference counts code points.

use std::collections::VecDeque;

pub const DEFAULT_CHUNK_SIZE: usize = 1000;
pub const DEFAULT_CHUNK_OVERLAP: usize = 200;

const SEPARATORS: [&str; 4] = ["\n\n", "\n", " ", ""];

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ChunkError {
    #[error("the chunk size must be at least 1")]
    ZeroSize,
    #[error("the overlap must be smaller than the chunk size")]
    OverlapNotBelowSize,
}

pub fn split(text: &str, size: usize, overlap: usize) -> Result<Vec<String>, ChunkError> {
    if size == 0 {
        return Err(ChunkError::ZeroSize);
    }
    if overlap >= size {
        return Err(ChunkError::OverlapNotBelowSize);
    }
    Ok(Splitter { size, overlap }.split(text, &SEPARATORS))
}

struct Splitter {
    size: usize,
    overlap: usize,
}

fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn length(text: &str) -> usize {
    text.chars().count()
}

impl Splitter {
    fn split(&self, text: &str, separators: &[&str]) -> Vec<String> {
        let mut separator = separators.last().copied().unwrap_or_default();
        let mut finer: &[&str] = &[];
        for (index, candidate) in separators.iter().enumerate() {
            if candidate.is_empty() {
                separator = candidate;
                break;
            }
            if text.contains(candidate) {
                separator = candidate;
                finer = separators.get(index + 1..).unwrap_or_default();
                break;
            }
        }
        let splits: Vec<String> = if separator.is_empty() {
            text.chars().map(String::from).collect()
        } else {
            text.split(separator).map(str::to_owned).collect()
        };
        let mut chunks = Vec::new();
        let mut good: Vec<String> = Vec::new();
        for piece in splits {
            if length(&piece) < self.size {
                good.push(piece);
                continue;
            }
            if !good.is_empty() {
                chunks.extend(self.merge(&good, separator));
                good.clear();
            }
            if finer.is_empty() {
                chunks.extend(self.force_split(&piece));
            } else {
                chunks.extend(self.split(&piece, finer));
            }
        }
        if !good.is_empty() {
            chunks.extend(self.merge(&good, separator));
        }
        chunks
    }

    fn merge(&self, splits: &[String], separator: &str) -> Vec<String> {
        let separator_len = length(separator) as i64;
        let size = self.size as i64;
        let overlap = self.overlap as i64;
        let mut chunks = Vec::new();
        let mut current: VecDeque<&str> = VecDeque::new();
        let mut current_length: i64 = 0;
        for piece in splits {
            let piece_len = length(piece) as i64;
            let gap = if current.is_empty() { 0 } else { separator_len };
            if current_length + piece_len + gap > size && !current.is_empty() {
                push_chunk(&mut chunks, &current, separator);
                while current_length > overlap && current.len() > 1 {
                    if let Some(removed) = current.pop_front() {
                        current_length -= length(removed) as i64 + separator_len;
                    }
                }
            }
            current.push_back(piece);
            current_length += piece_len + gap;
        }
        if !current.is_empty() {
            push_chunk(&mut chunks, &current, separator);
        }
        chunks
    }

    fn force_split(&self, text: &str) -> Vec<String> {
        let characters: Vec<char> = text.chars().collect();
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < characters.len() {
            let end = (start + self.size).min(characters.len());
            let chunk: String = characters.iter().skip(start).take(end - start).collect();
            let chunk = strip(&chunk);
            if !chunk.is_empty() {
                chunks.push(chunk.to_owned());
            }
            start = if start + self.size < characters.len() {
                start + self.size - self.overlap
            } else {
                characters.len()
            };
        }
        chunks
    }
}

fn push_chunk(chunks: &mut Vec<String>, current: &VecDeque<&str>, separator: &str) {
    let joined = current.iter().copied().collect::<Vec<_>>().join(separator);
    let text = strip(&joined);
    if !text.is_empty() {
        chunks.push(text.to_owned());
    }
}
