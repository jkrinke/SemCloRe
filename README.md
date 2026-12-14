# <img src="docs/assets/semclore-icon.png" width="48" height="48" align="absmiddle" alt=""> SemCloRe

SemCloRe (*Semantic Clone Detection with Review*) detects code clones and can
annotate matches with decision-model review. It compares methods, functions or
complete files within one project or between two projects using configurable
source representations and a thresholded primary comparator. Secondary scores
and clone-type labels can add further evidence to accepted pairs.

The Python package and command are both named `semclore`.

## Install

Use Python 3.11 or later. The core requires no third-party packages. Parsing,
accelerated kernels, Chroma indexing and developer tools are optional extras.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[parsing,performance]'
.venv/bin/semclore --help
```

The 1.1 development parsing extra builds its pinned C++, Python and TypeScript/TSX grammars
from source and requires a C11 compiler and Python development headers.

For development, add `dev`; for Chroma, add `indexing`. Dependencies can be installed
in this local environment without a new Homebrew installation.

## Compare source

```sh
.venv/bin/semclore detect project --primary token-jaccard --target functional --output clones
.venv/bin/semclore detect project --file --primary levenshtein --threshold 0.8 --output files
.venv/bin/semclore detect projectA projectB --mode between --primary token-jaccard --output cross-project
```

The default unit is a method and the primary comparator is `line-lcs`. An explicit
threshold overrides packaged defaults. Supported defaults depend on the target,
representation, comparator and embedding model identity. They indicate similarity,
not behavioural equivalence or universal performance on a new project.

For declared Python source versions, select `--python-dialect python2` (2.7) or
`--python-dialect python3` (the host interpreter's minor version), with an explicit
threshold. Leaving it unset preserves existing behaviour. See
[Python source dialects](docs/manual.md#python-source-dialects) for parser
requirements, source preservation and coverage semantics.

For opt-in compatibility analysis of mixed Python sources, select
`--python-dialect python3-then-python2` with an explicit threshold. It tries Python 2
only after a whole-source Python 3 syntax rejection, records the attempts and uses
one profile per source. Successful syntax selection does not establish the source's
original Python version. See [Python dialect fallback](docs/manual.md#python-dialect-fallback).

For explicit compatibility with Rust `try!` macro calls, add `--rust-try-macro`
and an explicit threshold. It records the requested compatibility without inferring
an original edition or validating a complete Rust edition. Defaults are unchanged.
See [Rust try-macro compatibility](docs/manual.md#rust-try-macro-compatibility).

For explicit Java underscore-identifier compatibility, add
`--java-underscore-identifiers` and an explicit threshold. It preserves original
names and locations without inferring Java 8 provenance or validating a full
source version. See [Java underscore identifiers](docs/manual.md#java-underscore-identifiers).

Use `--secondary` repeatedly to report additional scores for primary matches.
Candidate selection supports exhaustive comparison, size windows and embedding
retrieval. Index reuse is currently within one process. Optional `--classify-clones`
adds T1, T2, T3S, T3M or T3W labels.

Python source layout preserves retained literal contents by default, including
literal newlines, indentation and trailing spaces. Layout-enabled profiles such as
`comments` require an explicit threshold for this representation. Use
`--layout-literals normalize` to reproduce historical layout behaviour, which can
change literal contents. Literal-preserving layout currently supports Python only;
other languages require `normalize` when layout is enabled and literals are retained.
Raw mode and explicit literal abstraction are unaffected. See
[literal-preserving layout](docs/manual.md#literal-preserving-layout).

For Python formatting-insensitive comparisons, add `--python-whitespace canonical`
with a layout-enabled profile and an explicit threshold. This optional token
representation standardizes spacing and relative block indentation while retaining
literal contents. Comment removal remains a separate choice. See
[canonical Python whitespace](docs/manual.md#canonical-python-whitespace) for examples
and limits.

## CPU parallel comparison

Use `--workers N` to score candidate pairs in bounded worker processes with a
built-in CPU primary comparator. The default is 1 (in-process).

```sh
.venv/bin/semclore detect projectA projectB --mode between --primary line-lcs \
  --threshold 0.7 --workers 4 --output cross-project
```

This preserves the chosen representation, candidates, scores and thresholds;
`nicad-lcs` alone does not reproduce NiCad extraction or normalisation. Candidate
generation and secondary annotations remain in the parent process.
Each worker holds a copy of the prepared comparison state. Profile one worker,
then increase within the host's available CPU and memory allocation. See
[CPU parallelism](docs/manual.md#cpu-parallelism) for limits and timing semantics.

Use `--extraction-workers N` independently to parallelise source reading, parsing,
rendering and normalisation. Both controls default to 1. The extraction pool closes
before scoring starts; worker counts apply to separate phases, not nested pools.

```sh
.venv/bin/semclore detect project --primary line-lcs --threshold 0.7 \
  --extraction-workers 4 --workers 4 --output clones
```

For zero-distance `nicad-lcs`, `--pair-filter identity` indexes equal comparison-line
sequences while preserving eligible pairs. Start with serial scoring for this cheap
kernel and measure before increasing the worker count. See the
[parallel extraction guide](docs/manual.md#parallel-source-extraction).

## Ollama embeddings

The tool can use Ollama to create embeddings and then computes pairwise cosine
similarity locally. Install and start [Ollama](https://ollama.com), then pull an
embedding model explicitly. For example:

```sh
ollama pull jina-code-embeddings:1.5b-last
.venv/bin/semclore models --ollama-url http://localhost:11434
.venv/bin/semclore detect project --primary ollama-cosine --threshold 0.85 \
  --ollama-url http://localhost:11434 \
  --ollama-model jina-code-embeddings:1.5b-last --output embedding-report
```

Use the exact model name reported by your Ollama installation. The threshold is
only an example; choose one appropriate to your model and representation. You can
also add `ollama-cosine` as a secondary score to a textual primary comparator.
The CLI does not install or pull models automatically. For a remote Ollama server,
set its reachable base URL with `--ollama-url` and set up any required SSH tunnel
before running the CLI.
See [embedding setup and configuration](docs/manual.md#use-an-embedding-server).
To use separate Ollama services for embeddings and decision review, see the
[separate-instance guidance](docs/manual.md#using-separate-ollama-instances).

For hosted embeddings, select the `openrouter-cosine` comparator, set
`OPENROUTER_API_KEY`, and configure an explicit threshold and model in TOML. This
sends source text to OpenRouter. See the [OpenRouter embedding example](examples/embeddings-openrouter.toml)
and [provider details](docs/manual.md#openrouter-embedding-models).

## Decision-model annotations

Use Ollama models that advertise native System One decision capability. The
client does not call chat/generate or download models implicitly. Choice questions,
Boolean `noul` questions and ordinal `score` questions have distinct output contracts.
A review annotates a primary match; it does not silently remove the match.

Install and start Ollama, then choose a decision-capable model and pull it
explicitly if needed. For example:

```sh
ollama pull d3:9b-q8_0
.venv/bin/semclore detect project --primary token-jaccard --threshold 0.8 \
  --validate-pairs --decision-model d3:9b-q8_0 \
  --validation-ollama-url http://localhost:11434 --output reviewed
```

Use a model that supports Ollama's native System One endpoint; ordinary chat models
are not sufficient. Change the URL if your Ollama server is elsewhere. See
[decision-model setup](docs/decision-models.md) for model capability, context,
prompt and configuration details. The [runnable examples](docs/examples.md#provider-backed-examples)
cover choice, Boolean, and ordinal reviews with an installed tag.

Required contexts are checked against both saved model parameters and the actual
loaded context. Records preserve requested and returned model identities. Cloud
aliases can use explicitly declared remote names, but their catalogue digests do
not pin remote weights and their contexts cannot be verified locally. See the
[identity and context contract](docs/decision-models.md).

Provider failures abort product validation and remain distinct from model
abstention. Selective annotation retains every primary match and cannot recover
primary misses. Automatic final filtering is not enabled.

### OpenRouter decision models

For hosted native decision models, create an OpenRouter API key, ensure the account
has any required credits, and export the key in your shell. Then select the provider
and a supported model:

```sh
export OPENROUTER_API_KEY="your-key"
.venv/bin/semclore detect project --primary token-jaccard --threshold 0.8 \
  --validate-pairs --validation-provider openrouter \
  --validation-api-key-env OPENROUTER_API_KEY \
  --decision-model typesafe/jev-1.14 --output hosted-review
```

OpenRouter requests use its native Decisions API, not generated chat text. The
supported choices include JEV, Liquid D1/D1 Ultra, Mercury Decide and Perplexity
Decider models; see [OpenRouter model setup and the supported model list](docs/decision-models.md#jev-through-openrouter).
This sends selected source snippets to the hosted provider. Keep API keys out of
project files and source control.

Use `--offline` to require cache-only embedding preparation and restrict decision
validation to a loopback Ollama endpoint. Embedding cache entries need an
`expected_model_digest` or explicit `cache_identity`; missing vectors fail without
network access. See [offline mode](docs/manual.md#offline-mode).

## Documentation

For large textual runs, `--format bundle --output run-v1` writes a versioned
manifest, aggregate summary and bounded gzip JSONL shards. Source text and
connected-component groups are omitted by default in this mode. Accepted pairs
and diagnostics use disk spools rather than growing report lists. See the
[bundle format and limits](docs/manual.md#streamed-result-bundles) before running
large cells; the source corpus and comparator/index state still require memory.

- [Manual](docs/manual.md): configuration, methods/files, source transforms and reports.
- [Runnable examples](docs/examples.md): commands, prerequisites and expected results.
- [Comparators](docs/comparators.md): score semantics and plugin contracts.
- [Indexing/querying](docs/indexing-and-query.md): within/between modes and reuse.
- [Candidate filtering](docs/candidate-filtering.md): size, bounds and embedding strategies.
- [Clone classification](docs/clone-classification.md): optional type labels.
- [Pair validation](docs/pair-validation.md): choice annotations and model identity.
- [Native decision models](docs/decision-models.md): typed primitives, context and routing.
- [Development](docs/developer.md): source contracts and assurance.

## Checks

```sh
.venv/bin/python -m pip install -e '.[dev,parsing,performance,indexing]'
.venv/bin/python -m semclore --help
.venv/bin/python scripts/check.py
.venv/bin/python -m build
```

Use the repository's local `.venv`. The check script runs formatting, lint, typing,
security, tests with coverage and dependency consistency checks. Product tests use
synthetic fixtures and require no research checkout. See the
[developer guide](docs/developer.md) for optional live tests and package smoke
checks. Review examples, CLI help and built package contents when adding options.

GitHub PR checks cover Python 3.11–3.14, pinned dependencies, Chroma indexing and
dependency auditing. Windows/macOS portability runs weekly and on manual dispatch.
Documentation-only changes use lightweight checks. CodeQL findings are retained as
workflow artifacts and checked locally in CI, without code-scanning uploads. See
[PR checks and audit exceptions](docs/developer.md#github-pr-checks).

An opt-in Linux system test downloads a pinned Ollama release, pulls small embedding
and decision models into an isolated cache, and runs synthetic end-to-end checks:

```sh
.venv/bin/python scripts/system_test.py
```

This is separate from CI and `scripts/check.py`. It requires `zstd`, network access,
and enough local disk/RAM for Ollama and its models. It does not use a benchmark or
calibrate thresholds; see the [system-test guide](docs/developer.md#local-ollama-system-test).

## Repository scope

This repository contains the product, unit tests and operational documentation.
Keep research corpora, evaluation runners, experimental results and manuscripts
outside this repository. Studies must pin the exact product source or package
and preserve sealed snapshots when interfaces change. Exploratory research
policies do not become product defaults.

No source-project Git history is included.

## Licence

SemCloRe is licensed under the [MIT License](LICENSE).
