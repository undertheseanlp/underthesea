"""Convert the UVD corpus (data.yaml) to Label Studio tasks.

Each task is one entry of the dictionary, which is a word with one part of speech.
The current content of the entry is attached as a prediction, so annotators
only have to edit what is wrong.
"""
import json
import sys

import yaml


def format_entry(defs):
    """Format definitions and their examples as plain text"""
    lines = []
    for i, item in enumerate(defs, 1):
        lines.append(f"{i}. {item['def']}")
        lines += [f"   - {example}" for example in item["examples"] if example]
    return "\n".join(lines)


def build_task(word, entry):
    tag, defs = entry["tag"], entry["defs"]
    return {
        "data": {"word": word, "tag": tag, "entry": format_entry(defs)},
        "predictions": [{
            "model_version": "UVD",
            "result": [
                {
                    "from_name": "tag",
                    "to_name": "entry",
                    "type": "choices",
                    "value": {"choices": [tag]},
                },
                {
                    "from_name": "definitions",
                    "to_name": "entry",
                    "type": "textarea",
                    "value": {"text": [item["def"] for item in defs]},
                },
            ],
        }],
    }


def build_tasks(dictionary):
    return [build_task(word, entry) for word, entries in dictionary.items() for entry in entries]


if __name__ == "__main__":
    input_file, output_file = sys.argv[1:]
    with open(input_file, encoding="utf-8") as f:
        tasks = build_tasks(yaml.safe_load(f))
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    print(f"Built {len(tasks)} tasks")
