# underthesea_launcher (prototype)

A native `underthesea` command that answers `underthesea dictionary` without starting Python.
It is not part of the official packages or of the release workflows.

- The lookup is `underthesea_core/src/dictionary.rs`, which the Python class `Dictionary2026` uses too.
- The binary embeds `underthesea/dictionary/uvd_2026/data.jsonl` and does a binary search in it.
- Every other command line, including `--help` and usage errors, is passed to `underthesea-py`,
  the Python command installed next to the binary.
- `build_wheel.py` puts the binary in a copy of the pure Python wheel. The result is a
  `py3-none-<platform>` wheel: one per platform, not one per Python version.

The behaviour must stay the same as the `dictionary` command in `underthesea/cli.py`.
