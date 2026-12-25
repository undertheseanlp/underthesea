//! Native `underthesea` command.
//!
//! `underthesea dictionary [--json] [--version] WORD...` is answered here, by the Rust
//! dictionary of underthesea_core, with the data embedded in the binary. Any other command line, including help and usage errors, is passed
//! to the Python command `underthesea-py`, which is installed next to this binary.
//! The behaviour must stay the same as `dictionary` in underthesea/cli.py.

use std::env;
use std::ffi::OsString;
use std::io::{self, Write};
use std::process::{exit, Command};

use serde_json::Value;

// The same source file as in underthesea_core, without its Python bindings
#[path = "../../underthesea_core/src/dictionary.rs"]
mod dictionary;
use dictionary::{is_space, normalize, Dictionary};

static DATA: &str = include_str!("../../../underthesea/dictionary/uvd_2026/data.jsonl");
static VERSION: &str = include_str!("../../../underthesea/dictionary/uvd_2026/VERSION");

fn format_entry(entry: &Value) -> String {
    let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
    let senses = entry["senses"].as_array().expect("senses");
    let mut out = text(&entry["word"]) + "\n";
    if senses.is_empty() {
        out += "  (chưa có định nghĩa)\n";
    }
    for (i, sense) in senses.iter().enumerate() {
        out += &format!(
            "  {}. [{}] {}\n",
            i + 1,
            text(&sense["pos"]),
            text(&sense["definition"])
        );
        let example = text(&sense["example"]);
        if !example.is_empty() {
            out += &format!("     Ví dụ: {example}\n");
        }
    }
    let sources: Vec<String> = entry["sources"]
        .as_array()
        .expect("sources")
        .iter()
        .map(text)
        .collect();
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
    let mut query = Query {
        word: String::new(),
        json: false,
        version: false,
    };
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
        let count = Dictionary::new(DATA).count();
        writeln!(
            out,
            "Underthesea Vietnamese Dictionary {} ({count} words)",
            VERSION.trim()
        )?;
        return Ok(0);
    }
    let dictionary = Dictionary::new(DATA);
    if let Some(line) = dictionary.lookup(&query.word) {
        let entry: Value = serde_json::from_str(line)?;
        let text = if query.json {
            serde_json::to_string_pretty(&entry)? + "\n"
        } else {
            format_entry(&entry)
        };
        out.write_all(text.as_bytes())?;
        return Ok(0);
    }
    let mut err = io::stderr().lock();
    writeln!(
        err,
        "Không tìm thấy từ: {}",
        query.word.trim_matches(is_space)
    )?;
    let similar = dictionary.search(&query.word, 10);
    if !similar.is_empty() {
        writeln!(err, "Các mục có chứa từ này: {}", similar.join(", "))?;
    }
    Ok(1)
}

fn run_python(args: &[OsString]) -> i32 {
    let path = env::current_exe()
        .and_then(|path| path.canonicalize())
        .unwrap_or_default();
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
