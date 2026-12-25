"""Build underthesea/dictionary/uvd_2026/data.jsonl. Run from any folder:

    python extensions/datasets/DI_Vietnamese-UVD/scripts/build_2026.py
"""
import json
import unicodedata
from pathlib import Path

import yaml

from underthesea.dictionary import Dictionary

CORPUS = Path(__file__).resolve().parents[1] / "corpus"
OUTPUT = Path(__file__).resolve().parents[4] / "underthesea" / "dictionary" / "uvd_2026" / "data.jsonl"


def normalize(word):
    return " ".join(unicodedata.normalize("NFC", word).split())


def main():
    entries = {}

    def add(word, sources, senses=()):
        entry = entries.setdefault(normalize(word), {"sources": set(), "senses": []})
        entry["sources"].update(sources)
        entry["senses"].extend(senses)

    # Words of the three source dictionaries
    with open(CORPUS / "dictionary" / "words.txt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                add(item["text"], item["source"])
    # Definitions of the dictionary shipped since underthesea 1.7
    for word, senses in Dictionary.Instance().words.items():
        add(word, ["underthesea"], [{k: s[k].strip() for k in ("pos", "sub_pos", "definition", "example")} for s in senses])
    with open(CORPUS / "additions_2026.yaml", encoding="utf-8") as f:
        for item in yaml.safe_load(f):
            add(item["word"], ["underthesea"], item["senses"])

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        for word in sorted(entries):
            entry = {"word": word, "sources": sorted(entries[word]["sources"]), "senses": entries[word]["senses"]}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print("Words:", len(entries))
    print("Words with a definition:", sum(bool(e["senses"]) for e in entries.values()))
    print("Senses:", sum(len(e["senses"]) for e in entries.values()))


if __name__ == "__main__":
    main()
