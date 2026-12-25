# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `underthesea dictionary` — look up a word in the new Underthesea Vietnamese Dictionary 2026 (79,367 words, 31,331 with definitions), also available as `underthesea.dictionary.Dictionary2026`

### Changed

- `word_tokenize` uses a model retrained on `UTS_WTK`; "chàng trai" is now one word ([#397](https://github.com/undertheseanlp/underthesea/issues/397))
- `import underthesea` and the `underthesea` command start faster: functions are imported when they are first used, and `Dictionary2026` uses a Rust dictionary in `underthesea_core`, which searches the data file instead of loading it

### Fixed

- `CRFTrainer` ignored the dictionary of the model when training

## [9.6.0] - 2026-12-24

### Added

- `asr(audio)` and `underthesea asr` — Vietnamese speech recognition with Whisper models, under a new `[voice-asr]` extra ([#173](https://github.com/undertheseanlp/underthesea/issues/173))
- `pos_tag(text, model="tre-1")` — CRF POS tagger with Universal POS tags (UPOS), using the [Tre-1](https://huggingface.co/undertheseanlp/tre-1) model ([#894](https://github.com/undertheseanlp/underthesea/issues/894))
- `underthesea chat` — local chat TUI bridging the `claude` CLI ([#1021](https://github.com/undertheseanlp/underthesea/pull/1021))
  - Spawns `claude --print --output-format=stream-json --verbose` per turn and parses the JSONL event stream (system / assistant / result), so the user's existing `claude login` subscription provides the LLM with no API key or per-token cost
  - Tracks `session_id` from the first system event and replays it as `--resume <id>` on subsequent turns to keep conversation context
  - Each invocation starts a fresh timestamped session (`YYYY-MM-DD_HH-MM-SS`) under `~/.underthesea/assistant/<name>.md` (format compatible with the upcoming MarkdownMemory abstraction); pass `--session <name>` to resume a saved chat
  - Textual chat UI inspired by [OpenClaw](https://github.com/openclaw/openclaw): no header bar, no widget borders, a full-width slate bar (`#2a3447`) for user input, plain text for assistant replies streamed token-by-token, a single-line dim status footer showing `state | workspace/session | model | session_id | tokens/200k`
  - `ClaudeBridge` is async-iterable and used standalone of the TUI; `Session` provides atomic markdown round-trip
  - New `[assistant]` optional extra (`textual>=0.50`, `rich>=13.0`); the rest of the assistant module is import-safe without it
  - 19 unit tests (`tests/agent/assistant/test_bridge.py` + `test_session.py`) and 3 visual snapshot tests via `pytest-textual-snapshot` (`tests/agent/assistant/test_tui_snapshot.py`) under a new `[test-tui]` extra
  - End-to-end terminal tests live in a sibling `workspace_underthesea/e2e_tests/` Node project driven by [`@microsoft/tui-test`](https://github.com/microsoft/tui-test), covering both the underthesea chat TUI and the upstream `openclaw chat` against a parallel persona workspace
- `restore_diacritics(text)` — restore diacritics for Vietnamese text written without them ([#1076](https://github.com/undertheseanlp/underthesea/pull/1076))
- `restore_diacritics` option for `word_tokenize` and `pos_tag` ([#200](https://github.com/undertheseanlp/underthesea/issues/200))
- `tts(text, backend="vieneu")` — optional VieNeu-TTS backend, under a new `[voice-vieneu]` extra ([#1048](https://github.com/undertheseanlp/underthesea/pull/1048))
- `dependency_parse` accepts a list of sentences and parses them in batches ([#1038](https://github.com/undertheseanlp/underthesea/pull/1038))
- Agent: parallel tool calls, tool error recovery, `@tool` decorator, retry of transient HTTP failures and token usage tracking ([#1015](https://github.com/undertheseanlp/underthesea/pull/1015))

### Changed

- Rename CLI commands so the verb form matches the upstream OpenClaw surface ([#1021](https://github.com/undertheseanlp/underthesea/pull/1021))
  - `underthesea chat` — was `underthesea assistant` (the chat TUI introduced in this release)
  - `underthesea agent` — was `underthesea chat` (the Next.js + Node web app already shipped in v9.4)
- Agent: tool failures are now fed back to the model by default; pass `tool_error_handling="raise"` for the previous behavior ([#1015](https://github.com/undertheseanlp/underthesea/pull/1015))
- Agent: update the default Anthropic and Gemini models, whose previous versions were retired ([#1059](https://github.com/undertheseanlp/underthesea/pull/1059))
- Speed up untagged word tokenization ([#1134](https://github.com/undertheseanlp/underthesea/pull/1134))

### Fixed

- Make the pipeline functions safe to call from several threads and processes ([#98](https://github.com/undertheseanlp/underthesea/issues/98))
  - Models are loaded once under a lock: concurrent first calls no longer fail with `'NoneType' object has no attribute 'process'`
  - Downloaded models are moved into the cache atomically, so a concurrent reader never sees a partial file
- `tts` with recent JAX versions, which removed the `a_min`/`a_max` arguments of `jnp.clip`, and add the missing `scipy` dependency to `[voice]` ([#173](https://github.com/undertheseanlp/underthesea/issues/173))
- `fixed_words` no longer leaks into later `word_tokenize` calls ([#1075](https://github.com/undertheseanlp/underthesea/pull/1075))
- `ner` in deep mode keeps hyphenated person names as one entity ([#1121](https://github.com/undertheseanlp/underthesea/pull/1121))
- Repeated `pos_tag` v2 calls after the model is cached ([#1084](https://github.com/undertheseanlp/underthesea/pull/1084))
- `import underthesea` no longer loads the translation backend ([#1053](https://github.com/undertheseanlp/underthesea/pull/1053)) or changes the root logger of the host application ([#1051](https://github.com/undertheseanlp/underthesea/pull/1051))
- Anthropic provider skips `temperature` for models that reject it ([#1128](https://github.com/undertheseanlp/underthesea/pull/1128))
- Gemini provider groups parallel tool responses, uses the real function name ([#1130](https://github.com/undertheseanlp/underthesea/pull/1130)) and preserves `thoughtSignature` ([#1129](https://github.com/undertheseanlp/underthesea/pull/1129))

### Documentation

- Pivot the `docs/research/personal-ai-os/` notes to a global growth positioning ([#1020](https://github.com/undertheseanlp/underthesea/pull/1020))
  - Roadmap rewritten as three milestones — M1 Smallest Agent Framework + Free TUI Assistant, M2 Personal AI OS in Pure Python, M3 Growth Amplification
  - Drop the multi-agent orchestrator phase from the 6-month plan; drop Vietnamese-specific channel work (Zalo) in favor of global ones (Telegram / Slack / Email / Discord); add explicit non-goal about not using Vietnamese identity as a marketing lever

## [9.5.0] - 2026-05-17

### Added

- A2A-compatible HTTP server adapter `underthesea.agent.server` ([#1016](https://github.com/undertheseanlp/underthesea/pull/1016))
  - `make_app(agent, path=...)` — raw ASGI callable (no web framework dep at the library level); plug into uvicorn / hypercorn / daphne / granian
  - `serve(agent, ui=True)` — one-line uvicorn entrypoint with bundled chat UI at `{path}/ui`, JSON-RPC `message/stream` over HTTP+SSE, and a discoverable `AgentCard` at `{path}/.well-known/agent-card.json`
  - Per-session `Agent` clone per A2A `contextId` so each conversation keeps isolated history
  - Tool calls stream live as `tool_call` artifacts via a ContextVar hook around each `Tool.func` — the `Agent` class itself is unchanged
  - Sync `Agent.__call__` offloaded via `asyncio.to_thread` to keep the event loop responsive
  - Bundled chat UI is generic: title from `AgentCard`, RPC URL auto-discovered from `window.location`, modal-based agent card viewer
  - New `[agent-server]` extra (`uvicorn + starlette + httpx`, version ranges aligned with [google-adk-python](https://github.com/google/adk-python))
  - 17 tests via `httpx.ASGITransport`; new `ci-agent` workflow runs them on every PR

### Fixed

- `agent/wiki.py` ruff lint errors (unused `os` import, two `B904` missing `raise ... from`) that previously blocked CI on any PR ([#1016](https://github.com/undertheseanlp/underthesea/pull/1016))

## [9.4.0] - 2026-04-11

### Added

- Agent tracing with local file and Langfuse support ([#1003](https://github.com/undertheseanlp/underthesea/pull/1003))
  - `LocalTracer`: auto-saves JSON traces to `~/.underthesea/traces/` with datetime-prefixed filenames
  - `LangfuseTracer`: sends traces to Langfuse v4 with full hierarchy (agent → generation → tool), token usage, and cost tracking
  - `@trace` decorator with `contextvars`-based nesting — inner calls become child spans automatically
  - Agent auto-traces by default (like Claude Code), disable with `UNDERTHESEA_TRACE_DISABLED=1`
  - Agent inherits `@trace()` context — no explicit tracer needed when called inside a decorated function
  - 48 tests covering LocalTracer, LangfuseTracer, decorator, Agent integration, context inheritance, env var toggle
- Add Chat App for AI Agent ([#893](https://github.com/undertheseanlp/underthesea/pull/893))

### Changed

- Rebrand Underthesea as Agentic AI Toolkit from v9.3.0 ([#997](https://github.com/undertheseanlp/underthesea/pull/997))

### Documentation

- Add agent harness current state assessment and roadmap ([#1002](https://github.com/undertheseanlp/underthesea/pull/1002))
- Update sponsor count ([#998](https://github.com/undertheseanlp/underthesea/pull/998))

### Security

- Bump Next.js 16.1.6 → 16.2.3 to resolve vulnerabilities ([#1001](https://github.com/undertheseanlp/underthesea/pull/1001))
- Resolve Dependabot vulnerabilities ([#993](https://github.com/undertheseanlp/underthesea/pull/993))

## [9.3.0] - 2026-04-11

### Added

- Multi-provider agent harness with zero external LLM SDK dependencies ([#988](https://github.com/undertheseanlp/underthesea/pull/988))
  - Provider classes: `OpenAI`, `AzureOpenAI`, `Anthropic`, `Gemini` — each using raw HTTP (urllib + json)
  - `LLM` auto-detect: selects provider from env vars (Azure > OpenAI > Anthropic > Gemini)
  - Streaming: `Agent.stream()` + `chat_stream()` across all providers via SSE
  - Session manager: multi-session agents with context reset and structured handoff
  - 101 tests all passing
- Add address converter module for post-merger admin units ([#959](https://github.com/undertheseanlp/underthesea/pull/959))

### Changed

- Switch license from GPL-3.0 to Apache-2.0 ([#956](https://github.com/undertheseanlp/underthesea/pull/956))
- Improve `sent_tokenize` with trained Punkt parameters ([#970](https://github.com/undertheseanlp/underthesea/pull/970))
  - Replace hand-crafted abbreviation list (368) with data-trained parameters (1032 abbrevs, 378 sent_starters)
  - Add numeric period handling (`1.500.000`, `15.12.2025`)
  - Add ellipsis handling (`...` mid-sentence)
  - Add Vietnamese academic abbreviations (`PGS.`, `TS.`, `BS.`, `GS.`)
  - Accuracy on [sentence-segmentation-1](https://huggingface.co/datasets/undertheseanlp/sentence-segmentation-1): 57.7% → 60.0%

### Documentation

- Restructure README to focus on Agent, move NLP details to NLP.md
- Rewrite README in English
- Add technical reports for Language Identification and POS Tagging ([#954](https://github.com/undertheseanlp/underthesea/pull/954))
- Adopt Docusaurus-style versioning with version dropdown ([#968](https://github.com/undertheseanlp/underthesea/pull/968))

### Security

- Bump dependency versions ([#969](https://github.com/undertheseanlp/underthesea/pull/969), [#971](https://github.com/undertheseanlp/underthesea/pull/971), [#972](https://github.com/undertheseanlp/underthesea/pull/972), [#973](https://github.com/undertheseanlp/underthesea/pull/973), [#974](https://github.com/undertheseanlp/underthesea/pull/974), [#976](https://github.com/undertheseanlp/underthesea/pull/976), [#977](https://github.com/undertheseanlp/underthesea/pull/977), [#978](https://github.com/undertheseanlp/underthesea/pull/978), [#979](https://github.com/undertheseanlp/underthesea/pull/979), [#980](https://github.com/undertheseanlp/underthesea/pull/980), [#981](https://github.com/undertheseanlp/underthesea/pull/981), [#982](https://github.com/undertheseanlp/underthesea/pull/982), [#986](https://github.com/undertheseanlp/underthesea/pull/986))

## [9.2.10] - 2026-02-07

### Changed

- Remove VERSION files and use `importlib.metadata` for dynamic versioning ([#950](https://github.com/undertheseanlp/underthesea/issues/950), [#951](https://github.com/undertheseanlp/underthesea/pull/951))
- Use Rust TextClassifier with `.bin` models for classification ([#935](https://github.com/undertheseanlp/underthesea/pull/935))
- Update sentiment models to use underthesea_core TextClassifier ([#946](https://github.com/undertheseanlp/underthesea/pull/946))
- Consolidate classification into single module ([#935](https://github.com/undertheseanlp/underthesea/pull/935))

### Added

- Add pure Rust FastText inference to underthesea_core ([#947](https://github.com/undertheseanlp/underthesea/pull/947))
- Add TextPreprocessor to underthesea_core for Vietnamese text preprocessing ([#942](https://github.com/undertheseanlp/underthesea/pull/942))
- Add underthesea_core API documentation ([#948](https://github.com/undertheseanlp/underthesea/pull/948))
- Add workflow to publish underthesea_core to crates.io ([#943](https://github.com/undertheseanlp/underthesea/pull/943))

### Documentation

- Separate sidebars for Technical Reports, API Reference, Datasets, and Changelog ([#945](https://github.com/undertheseanlp/underthesea/pull/945))
- Add blog posts for Rust-powered text classification and CRF ([#934](https://github.com/undertheseanlp/underthesea/pull/934), [#935](https://github.com/undertheseanlp/underthesea/pull/935))
- Rename docusaurus folder to docs ([#933](https://github.com/undertheseanlp/underthesea/pull/933))

### Security

- Bump jsonpath, django, @isaacs/brace-expansion dependencies ([#938](https://github.com/undertheseanlp/underthesea/pull/938), [#939](https://github.com/undertheseanlp/underthesea/pull/939), [#940](https://github.com/undertheseanlp/underthesea/pull/940), [#944](https://github.com/undertheseanlp/underthesea/pull/944))

## [9.2.0] - 2026-01-31

### Added

- Add Agent class with custom tools support using OpenAI function calling ([GH-712](https://github.com/undertheseanlp/underthesea/issues/712))
- Add default tools: calculator, datetime, web_search, wikipedia, shell, python, file operations ([GH-712](https://github.com/undertheseanlp/underthesea/issues/712))

### Changed

- Upgrade underthesea_core to 2.0.0 with L-BFGS optimizer ([#899](https://github.com/undertheseanlp/underthesea/pull/899))
  - 10x faster feature lookup with flat data structure
  - 1.24x faster than python-crfsuite for word segmentation
  - L-BFGS with OWL-QN for L1 regularization

## [9.1.5] - 2026-01-29

### Added

- Add Agent API with OpenAI and Azure OpenAI support ([GH-745](https://github.com/undertheseanlp/underthesea/issues/745), [#890](https://github.com/undertheseanlp/underthesea/pull/890))
- Add ParserTrainer for dependency parsing ([GH-392](https://github.com/undertheseanlp/underthesea/issues/392), [#880](https://github.com/undertheseanlp/underthesea/pull/880))
- Add POS tagger training pipeline ([GH-423](https://github.com/undertheseanlp/underthesea/issues/423), [#883](https://github.com/undertheseanlp/underthesea/pull/883))

### Documentation

- Add Vietnamese News Dataset (UVN) documentation ([GH-885](https://github.com/undertheseanlp/underthesea/issues/885), [#888](https://github.com/undertheseanlp/underthesea/pull/888), [#889](https://github.com/undertheseanlp/underthesea/pull/889))
- Add UVB dataset documentation ([GH-720](https://github.com/undertheseanlp/underthesea/issues/720), [#887](https://github.com/undertheseanlp/underthesea/pull/887))
- Add UUD-v0.1 dataset documentation ([#886](https://github.com/undertheseanlp/underthesea/pull/886))
- Add UTS Dictionary dataset documentation ([GH-622](https://github.com/undertheseanlp/underthesea/issues/622), [#884](https://github.com/undertheseanlp/underthesea/pull/884))

## [9.1.4] - 2026-01-24

### Added

- Implement Logistic Regression library in Rust ([#878](https://github.com/undertheseanlp/underthesea/pull/878))
- Implement CRF library in Rust ([#876](https://github.com/undertheseanlp/underthesea/pull/876))

### Changed

- Remove NLTK dependency ([#879](https://github.com/undertheseanlp/underthesea/pull/879))

### Security

- Fix Dependabot security vulnerabilities ([#874](https://github.com/undertheseanlp/underthesea/pull/874), [#875](https://github.com/undertheseanlp/underthesea/pull/875))

## [9.1.3] - 2026-01-24

### Added

- Add dependency tree visualization ([#867](https://github.com/undertheseanlp/underthesea/pull/867))

### Changed

- Support PyTorch v2 for dependency parsing ([#871](https://github.com/undertheseanlp/underthesea/pull/871))
- Update CP_Vietnamese-VLC README with HuggingFace dataset ([#872](https://github.com/undertheseanlp/underthesea/pull/872))

### Fixed

- Fix ValueError when loading DependencyParser from non-existent path ([#873](https://github.com/undertheseanlp/underthesea/pull/873))
- Fix KeyError in Sentence.__getattr__ ([#870](https://github.com/undertheseanlp/underthesea/pull/870))
- Fix TTS UnicodeDecodeError on Windows ([#869](https://github.com/undertheseanlp/underthesea/pull/869))
- Fix underthesea[voice] installation ([#868](https://github.com/undertheseanlp/underthesea/pull/868))

## [9.1.2] - 2026-01-24

### Added

- Add `labels` property to `classify` and `sentiment` functions ([#865](https://github.com/undertheseanlp/underthesea/pull/865))

### Fixed

- Fix sklearn >= 1.5 compatibility for loaded models ([#866](https://github.com/undertheseanlp/underthesea/pull/866))

## [9.1.1] - 2026-01-24

### Fixed

- Fix VERSION file to match pyproject.toml

## [9.1.0] - 2026-01-24

### Added

- Vietnamese-English translation module with `translate()` function ([#856](https://github.com/undertheseanlp/underthesea/pull/856))
- English to Vietnamese translation example in README ([#858](https://github.com/undertheseanlp/underthesea/pull/858))

### Changed

- Support Python 3.14, deprecate Python 3.9 ([#862](https://github.com/undertheseanlp/underthesea/pull/862))
- Migrate from Flake8/Pylint to Ruff for linting ([#857](https://github.com/undertheseanlp/underthesea/pull/857))

### Fixed

- Fix missing sdist (tar.gz) on PyPI for underthesea_core ([#859](https://github.com/undertheseanlp/underthesea/pull/859))

## [8.3.0] - 2025-09-28

### Added

- Train text classification model for dataset VNTC2017_BANK ([#819](https://github.com/undertheseanlp/underthesea/pull/819))
- Add datasets UTS2017_Bank ([#822](https://github.com/undertheseanlp/underthesea/pull/822))
- Add bank model ([#824](https://github.com/undertheseanlp/underthesea/pull/824))
- Build wheels for macOS x86-64 ([#820](https://github.com/undertheseanlp/underthesea/pull/820))

### Removed

- Remove flake8 as runtime dependency ([#818](https://github.com/undertheseanlp/underthesea/pull/818))

## [8.2.0] - 2025-09-21

### Changed

- Update project structure, create extensions/lab folder ([#812](https://github.com/undertheseanlp/underthesea/pull/812))
- Create Sonar Core 1 - System Card ([#813](https://github.com/undertheseanlp/underthesea/pull/813))
- Update output format of model sonar_core_1 ([#815](https://github.com/undertheseanlp/underthesea/pull/815))

## [8.1.0] - 2025-09-21

### Fixed

- Fix missing .pkl files ([#809](https://github.com/undertheseanlp/underthesea/pull/809))

## [8.0.1] - 2025-09-21

### Fixed

- Fix missing .txt files ([#806](https://github.com/undertheseanlp/underthesea/pull/806))

### Changed

- Update publish distribution to PyPI workflow ([#805](https://github.com/undertheseanlp/underthesea/pull/805))

### Security

- Security updates for dependencies

## [8.0.0] - 2025-09-20

### Added

- Underthesea Languages v2 ([#748](https://github.com/undertheseanlp/underthesea/pull/748))
- Interactive Page for Most Frequently Used Vietnamese Words ([#756](https://github.com/undertheseanlp/underthesea/pull/756))
- Support Python 3.12, 3.13 ([#777](https://github.com/undertheseanlp/underthesea/pull/777))

### Changed

- Update PyO3 API usage ([#768](https://github.com/undertheseanlp/underthesea/pull/768))
- Update project structure ([#790](https://github.com/undertheseanlp/underthesea/pull/790))

### Fixed

- Fix wrong global var in sent_tokenize ([#764](https://github.com/undertheseanlp/underthesea/pull/764))
- Fix logo in Readme.rst ([#761](https://github.com/undertheseanlp/underthesea/pull/761))

## [6.8.4] - 2024-06-22

### Added

- Add lang_detect module ([#733](https://github.com/undertheseanlp/underthesea/pull/733))

### Changed

- Optimize imports ([#741](https://github.com/undertheseanlp/underthesea/pull/741))
- Remove issue-manager workflow ([#726](https://github.com/undertheseanlp/underthesea/pull/726))

## [6.8.0] - 2023-09-23

### Added

- Release Source Distribution for underthesea_core ([#708](https://github.com/undertheseanlp/underthesea/pull/708))
- Create docker image for underthesea ([#711](https://github.com/undertheseanlp/underthesea/pull/711))

### Changed

- Code refactoring ([#713](https://github.com/undertheseanlp/underthesea/pull/713))

### Fixed

- Fix permission errors on removing downloaded models ([#715](https://github.com/undertheseanlp/underthesea/pull/715))

## [6.7.0] - 2023-07-28

### Added

- Zero shot classification with OpenAI API ([#700](https://github.com/undertheseanlp/underthesea/pull/700))

## [6.6.0] - 2023-07-27

### Fixed

- Fix bug word_tokenize ([#697](https://github.com/undertheseanlp/underthesea/pull/697))

## [6.5.0] - 2023-07-14

### Fixed

- Fix text_normalizer token rules

## [6.4.0] - 2023-07-14

### Fixed

- Fix fixed_words regex

## [6.3.0] - 2023-06-28

### Added

- Support MacOS ARM

## [6.2.0] - 2023-03-04

### Added

- Add Text to Speech API ([#668](https://github.com/undertheseanlp/underthesea/pull/668))
- Provide training script for word segmentation, pos tagging, and NER ([#666](https://github.com/undertheseanlp/underthesea/pull/666))
- Create UTS_Dictionary v1.0 datasets ([#663](https://github.com/undertheseanlp/underthesea/pull/663))

## [6.1.4] - 2023-02-26

### Added

- Support underthesea_core with Python 3.11 ([#659](https://github.com/undertheseanlp/underthesea/pull/659))

## [6.1.2] - 2023-02-15

### Added

- Add option fixed_words to tokenize and word_tokenize API ([#649](https://github.com/undertheseanlp/underthesea/pull/649))

## [6.0.0] - 2023-01-01

### Changed

- Version bump for 2023

## [1.4.1] - 2022-12-17

### Added

- Create underthesea app
- Add viet2ipa module
- Training NER model with VLSP2016 dataset using BERT

### Removed

- Remove unidecode as a dependency

## [1.3.5] - 2022-10-31

### Added

- Add Text Normalization module
- Release underthesea_core version 0.0.5a2
- Support GLIBC_2.17

### Changed

- Update resources path

### Fixed

- Fix function word_tokenize

## [1.3.4] - 2022-01-08

### Added

- Demo chatbot with rasa
- Lite version of underthesea
- Add build for Windows

### Changed

- Increase word_tokenize speed 1.5 times

## [1.3.3] - 2021-09-02

### Changed

- Update torch and transformer dependency

## [1.3.2] - 2021-08-04

### Added

- Publish two ABSA open datasets
- Add pipeline folder

### Changed

- Migrate from travis-ci to github actions
- Update ParserTrainer

## [1.3.1] - 2021-01-11

### Added

- Add ClassifierTrainer
- Add 3 new datasets

### Changed

- Compatible with newer version of scikit-learn
- Retrain classification and sentiment models

## [1.3.0] - 2020-12-11

### Added

- Dependency Parsing

### Removed

- Remove languageflow dependency
- Remove tabulate dependency

## [1.0.0] - 2017-03-01

### Added

- First release on PyPI
- First release on ReadTheDocs

[Unreleased]: https://github.com/undertheseanlp/underthesea/compare/v9.4.0...HEAD
[9.4.0]: https://github.com/undertheseanlp/underthesea/compare/v9.3.0...v9.4.0
[9.3.0]: https://github.com/undertheseanlp/underthesea/compare/underthesea-v9.2.10...v9.3.0
[9.2.10]: https://github.com/undertheseanlp/underthesea/compare/v9.2.0...underthesea-v9.2.10
[9.2.0]: https://github.com/undertheseanlp/underthesea/compare/v9.1.5...v9.2.0
[9.1.5]: https://github.com/undertheseanlp/underthesea/compare/v9.1.4...v9.1.5
[9.1.4]: https://github.com/undertheseanlp/underthesea/compare/v9.1.3...v9.1.4
[9.1.3]: https://github.com/undertheseanlp/underthesea/compare/v9.1.2...v9.1.3
[9.1.2]: https://github.com/undertheseanlp/underthesea/compare/v9.1.1...v9.1.2
[9.1.1]: https://github.com/undertheseanlp/underthesea/compare/v9.1.0...v9.1.1
[9.1.0]: https://github.com/undertheseanlp/underthesea/compare/v8.3.0...v9.1.0
[8.3.0]: https://github.com/undertheseanlp/underthesea/compare/v8.2.0...v8.3.0
[8.2.0]: https://github.com/undertheseanlp/underthesea/compare/v8.1.0...v8.2.0
[8.1.0]: https://github.com/undertheseanlp/underthesea/compare/v8.0.1...v8.1.0
[8.0.1]: https://github.com/undertheseanlp/underthesea/compare/v8.0.0...v8.0.1
[8.0.0]: https://github.com/undertheseanlp/underthesea/compare/v6.8.4...v8.0.0
[6.8.4]: https://github.com/undertheseanlp/underthesea/compare/v6.8.0...v6.8.4
[6.8.0]: https://github.com/undertheseanlp/underthesea/compare/v6.7.0...v6.8.0
[6.7.0]: https://github.com/undertheseanlp/underthesea/compare/v6.6.0...v6.7.0
[6.6.0]: https://github.com/undertheseanlp/underthesea/compare/v6.5.0...v6.6.0
[6.5.0]: https://github.com/undertheseanlp/underthesea/compare/v6.4.0...v6.5.0
[6.4.0]: https://github.com/undertheseanlp/underthesea/compare/v6.3.0...v6.4.0
[6.3.0]: https://github.com/undertheseanlp/underthesea/compare/v6.2.0...v6.3.0
[6.2.0]: https://github.com/undertheseanlp/underthesea/compare/v6.1.4...v6.2.0
[6.1.4]: https://github.com/undertheseanlp/underthesea/compare/v6.1.2...v6.1.4
[6.1.2]: https://github.com/undertheseanlp/underthesea/compare/v6.0.0...v6.1.2
[6.0.0]: https://github.com/undertheseanlp/underthesea/compare/v1.4.1...v6.0.0
[1.4.1]: https://github.com/undertheseanlp/underthesea/compare/v1.3.5...v1.4.1
[1.3.5]: https://github.com/undertheseanlp/underthesea/compare/v1.3.4...v1.3.5
[1.3.4]: https://github.com/undertheseanlp/underthesea/compare/v1.3.3...v1.3.4
[1.3.3]: https://github.com/undertheseanlp/underthesea/compare/v1.3.2...v1.3.3
[1.3.2]: https://github.com/undertheseanlp/underthesea/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/undertheseanlp/underthesea/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/undertheseanlp/underthesea/compare/v1.0.0...v1.3.0
[1.0.0]: https://github.com/undertheseanlp/underthesea/releases/tag/v1.0.0
