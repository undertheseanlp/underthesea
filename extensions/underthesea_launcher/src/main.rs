//! Native `underthesea` command.
//!
//! `underthesea dictionary [--json] [--version] WORD...` is answered here, with the dictionary
//! embedded in the binary. Any other command line, including help and usage errors, is passed
//! to the Python command `underthesea-py`, which is installed next to this binary.
//! The behaviour must stay the same as `dictionary` in underthesea/cli.py.

use std::cmp::Ordering;
use std::env;
use std::ffi::OsString;
use std::io::{self, Write};
use std::process::{exit, Command};

use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

/// One JSON entry per line, sorted by word in code point order, which is also UTF-8 byte order
static DATA: &str = include_str!("../../../underthesea/dictionary/uvd_2026/data.jsonl");
static VERSION: &str = include_str!("../../../underthesea/dictionary/uvd_2026/VERSION");
const PREFIX: &str = "{\"word\": ";

/// Same as `_normalize` in underthesea/dictionary/__init__.py
fn normalize(text: &str) -> String {
    let text: String = text.nfc().collect();
    // Python's str.split() also splits on these separators
    text.split(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The word of a line
fn word_of(line: &str) -> String {
    let rest = &line[PREFIX.len()..];
    let end = rest.find("\", \"sources\": ").expect("a word") + 1;
    if rest[..end].contains('\\') {
        serde_json::from_str(&rest[..end]).expect("a JSON string")
    } else {
        rest[1..end - 1].to_string()
    }
}

fn find(word: &str) -> Option<Value> {
    let bytes = DATA.as_bytes();
    let (mut low, mut high) = (0, bytes.len());
    while low < high {
        // The line which contains the middle byte
        let middle = (low + high) / 2;
        let start = bytes[low..middle].iter().rposition(|&b| b == b'\n').map_or(low, |i| low + i + 1);
        let end = bytes[middle..high].iter().position(|&b| b == b'\n').map_or(high, |i| middle + i + 1);
        let line = &DATA[start..end];
        match word_of(line).as_str().cmp(word) {
            Ordering::Equal => return Some(serde_json::from_str(line).expect("a JSON entry")),
            Ordering::Less => low = end,
            Ordering::Greater => high = start,
        }
    }
    None
}

fn search(text: &str, limit: usize) -> Vec<String> {
    let query = format!(" {} ", normalize(text).to_lowercase());
    let mut words: Vec<String> = DATA
        .lines()
        .map(word_of)
        .filter(|word| format!(" {} ", word.to_lowercase()).contains(&query))
        .collect();
    words.sort_by_cached_key(|word| (word.chars().count(), word.clone()));
    words.truncate(limit);
    words
}

fn format_entry(entry: &Value) -> String {
    let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
    let senses = entry["senses"].as_array().expect("senses");
    let mut out = text(&entry["word"]) + "\n";
    if senses.is_empty() {
        out += "  (chưa có định nghĩa)\n";
    }
    for (i, sense) in senses.iter().enumerate() {
        out += &format!("  {}. [{}] {}\n", i + 1, text(&sense["pos"]), text(&sense["definition"]));
        let example = text(&sense["example"]);
        if !example.is_empty() {
            out += &format!("     Ví dụ: {example}\n");
        }
    }
    let sources: Vec<String> = entry["sources"].as_array().expect("sources").iter().map(text).collect();
    out + &format!("Nguồn: {}\n", sources.join(", "))
}

struct Query {
    word: String,
    json: bool,
    version: bool,
}

/// None if the command line must be handled by Python
fn parse(args: &[OsString]) -> Option<Query> {
    if args.first()? != "dictionary" || env::var_os("_UNDERTHESEA_COMPLETE").is_some() {
        return None;
    }
    let mut query = Query { word: String::new(), json: false, version: false };
    let mut words = Vec::new();
    for arg in &args[1..] {
        match arg.to_str()? {
            "--json" => query.json = true,
            "--version" => query.version = true,
            other if other.starts_with('-') => return None,
            other => words.push(other),
        }
    }
    query.word = words.join(" ");
    // A missing word is a usage error
    (query.version || !normalize(&query.word).is_empty()).then_some(query)
}

fn run(query: &Query) -> io::Result<i32> {
    let mut out = io::stdout().lock();
    if query.version {
        let count = DATA.lines().count();
        writeln!(out, "Underthesea Vietnamese Dictionary {} ({count} words)", VERSION.trim())?;
        return Ok(0);
    }
    let word = normalize(&query.word);
    if let Some(entry) = find(&word).or_else(|| find(&word.to_lowercase())) {
        let text = if query.json {
            serde_json::to_string_pretty(&entry)? + "\n"
        } else {
            format_entry(&entry)
        };
        out.write_all(text.as_bytes())?;
        return Ok(0);
    }
    let mut err = io::stderr().lock();
    let is_space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    writeln!(err, "Không tìm thấy từ: {}", query.word.trim_matches(is_space))?;
    let similar = search(&word, 10);
    if !similar.is_empty() {
        writeln!(err, "Các mục có chứa từ này: {}", similar.join(", "))?;
    }
    Ok(1)
}

fn run_python(args: &[OsString]) -> i32 {
    let path = env::current_exe().and_then(|path| path.canonicalize()).unwrap_or_default();
    let path = path.with_file_name(format!("underthesea-py{}", env::consts::EXE_SUFFIX));
    let mut command = Command::new(&path);
    command.args(args);
    #[cfg(unix)]
    let error = std::os::unix::process::CommandExt::exec(&mut command);
    #[cfg(not(unix))]
    let error = match command.status() {
        Ok(status) => return status.code().unwrap_or(1),
        Err(error) => error,
    };
    eprintln!("underthesea: cannot run {}: {error}", path.display());
    1
}

fn main() {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    exit(match parse(&args) {
        // An error is a closed pipe
        Some(query) => run(&query).unwrap_or(1),
        None => run_python(&args),
    });
}
