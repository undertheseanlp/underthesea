//! Dictionary stored as JSON lines.
//!
//! Each line is an entry which starts with `{"word": "...", "sources": `. Lines are sorted by
//! word in code point order, which is also the byte order of UTF-8, so that a word is found with
//! a binary search and nothing has to be loaded. Entries are returned as their JSON line: other
//! fields are not interpreted here.
//!
//! This file does not depend on Python. extensions/underthesea_launcher compiles it too.

use std::borrow::Cow;
use std::cmp::Ordering;

use unicode_normalization::UnicodeNormalization;

const PREFIX: &str = "{\"word\": \"";
const NEXT_FIELD: &str = "\", \"sources\": ";

/// White space as in `str.split()` of Python, which includes the separators U+001C to U+001F
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// NFC, with single spaces between syllables
pub fn normalize(text: &str) -> String {
    let text: String = text.nfc().collect();
    text.split(is_space)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

pub struct Dictionary<'a> {
    data: &'a str,
}

impl<'a> Dictionary<'a> {
    pub fn new(data: &'a str) -> Self {
        Dictionary { data }
    }

    /// Number of entries
    pub fn count(&self) -> usize {
        self.data.lines().count()
    }

    /// The JSON line of a word. Falls back to the lowercase word
    pub fn lookup(&self, text: &str) -> Option<&'a str> {
        let word = normalize(text);
        self.find(&word).or_else(|| self.find(&word.to_lowercase()))
    }

    /// Words which contain all of `text` as whole syllables, shortest first
    pub fn search(&self, text: &str, limit: usize) -> Vec<String> {
        let query = format!(" {} ", normalize(text).to_lowercase());
        let mut words: Vec<_> = self
            .data
            .lines()
            .map(word_of)
            .filter(|word| format!(" {} ", word.to_lowercase()).contains(&query))
            .map(|word| (word.chars().count(), word))
            .collect();
        words.sort();
        words.truncate(limit);
        words
            .into_iter()
            .map(|(_, word)| word.into_owned())
            .collect()
    }

    fn find(&self, word: &str) -> Option<&'a str> {
        let bytes = self.data.as_bytes();
        let (mut low, mut high) = (0, bytes.len());
        while low < high {
            // The line which contains the middle byte
            let middle = low + (high - low) / 2;
            let start = bytes[low..middle]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(low, |i| low + i + 1);
            let end = bytes[middle..high]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(high, |i| middle + i + 1);
            let line = self.data[start..end].trim_end();
            match word_of(line).as_ref().cmp(word) {
                Ordering::Equal => return Some(line),
                Ordering::Less => low = end,
                Ordering::Greater => high = start,
            }
        }
        None
    }
}

/// The word of a line, or an empty string if the line is not an entry
fn word_of(line: &str) -> Cow<'_, str> {
    let Some(rest) = line.strip_prefix(PREFIX) else {
        return Cow::Borrowed("");
    };
    let word = &rest[..rest.find(NEXT_FIELD).unwrap_or(0)];
    if word.contains('\\') {
        Cow::Owned(serde_json::from_str(&format!("\"{word}\"")).unwrap_or_default())
    } else {
        Cow::Borrowed(word)
    }
}
