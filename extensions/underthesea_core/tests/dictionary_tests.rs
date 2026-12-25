use underthesea_core::dictionary::{normalize, Dictionary};

const DATA: &str = r#"{"word": "A", "sources": ["x"], "senses": []}
{"word": "a", "sources": ["x"], "senses": []}
{"word": "cô gái", "sources": ["x"], "senses": [{"pos": "N", "synonyms": ["thiếu nữ"]}]}
{"word": "gái", "sources": ["x"], "senses": []}
{"word": "độ \"không\" tuyệt đối", "sources": ["x"], "senses": []}
"#;

#[test]
fn test_lookup_every_line() {
    let dictionary = Dictionary::new(DATA);
    let words = ["A", "a", "cô gái", "gái", "độ \"không\" tuyệt đối"];
    assert_eq!(words.len(), dictionary.count());
    for (word, line) in words.iter().zip(DATA.lines()) {
        assert_eq!(Some(line), dictionary.lookup(word));
    }
    for word in ["", "0", "b", "cô", "zzz", "\u{10ffff}"] {
        assert_eq!(None, dictionary.lookup(word));
    }
    assert_eq!(None, Dictionary::new("").lookup("a"));
}

#[test]
fn test_lookup_normalizes_text() {
    let dictionary = Dictionary::new(DATA);
    let expected = dictionary.lookup("cô gái");
    assert!(expected.is_some());
    assert_eq!(expected, dictionary.lookup("  CÔ \u{a0} Gái\n"));
    assert_eq!(expected, dictionary.lookup("co\u{302} ga\u{301}i"));
    assert_eq!("a b", normalize("\u{1c}a\u{1f}b "));
}

#[test]
fn test_search() {
    let dictionary = Dictionary::new(DATA);
    assert_eq!(vec!["gái", "cô gái"], dictionary.search("GÁI", 10));
    assert_eq!(vec!["gái"], dictionary.search("gái", 1));
    assert_eq!(1, dictionary.search("\"không\"", 10).len());
    assert!(dictionary.search("gá", 10).is_empty());
}
