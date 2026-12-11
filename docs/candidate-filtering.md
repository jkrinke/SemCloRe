# Candidate filtering

A candidate strategy chooses which eligible pairs reach the primary comparator.
The primary threshold remains the only acceptance rule; secondaries still report
all requested scores for accepted pairs. All strategies enforce language, physical
self-comparison and overlap rules. The default is exhaustive (`none`). Filtering
works for methods and `--file`, and for self-query or A-against-B query.

## Strategies and guarantees

| Strategy | Preparation/query | Guarantee |
| --- | --- | --- |
| `none` | Language buckets; exhaustive pairs | Retains every eligible pair |
| `size` | Sort target sizes, query monotone windows | Heuristic; may lose primary matches |
| `bounds` | Primary-specific sorted size windows | Retains every primary match for supported kernels |
| `embedding`, `exact` | Explicit Ollama vectors; blocked exact cosine radius | Exact embedding gate, generally heuristic relative to another primary |
| `embedding`, `chroma` | Explicit Ollama vectors; cosine HNSW top-k and exact reranking | Approximate; both retrieval and top-k can lose matches |

`bounds` supports `nicad-lcs`, `line-lcs`, `levenshtein`, `edit-distance` and `exact`.
It infers lines or characters from the primary and the inclusive threshold.
Unsupported primaries fail rather than silently applying an unsafe bound. Empty
texts and threshold boundary cases use the actual kernel conventions.

## Size windows

Sizes are measured on the final comparison text, after the selected normalization,
rendering and line filtering. Choose `characters`, `tokens` or `lines` (default
`tokens`). Tokens use the detector's textual token splitting, not an AST size.
The factor is required and lies in [0,1]. For sizes a and b, retain the pair when
`abs(a-b) / max(a,b) <= factor`; two empty snippets are compatible. This symmetric
rule gives an order-independent version of a relative size window. Factor 0
keeps equal sizes; factor 1 keeps all sizes. It is not generally a safe bound for
embedding similarity or token-set similarity.

```sh
semclore detect ./project --primary levenshtein --threshold 0.85 --pair-filter size --filter-size-unit tokens --filter-size-factor 0.3 --output size-report
semclore detect ./project --primary nicad-lcs --threshold 0.3 --pair-filter bounds --output bounded-report
```

Sorting costs O(N log N); query cost includes the surviving windows. Equal-size
corpora can still generate every pair. Use `bounds` when a supported primary is
appropriate and retaining its exhaustive result is required.

## Embedding retrieval

Install NumPy through `.[performance]`. Chroma additionally requires
`.[indexing,performance]`; the tested optional dependency is Chroma 1.5.9 and can
be installed in a local venv without Linuxbrew. Model and endpoint must be selected
explicitly, either for the filter or via the existing Ollama comparator settings.
Only selected embedding preparation contacts the server; models are never pulled.

```sh
semclore detect ./A ./B --primary nicad-lcs --threshold 0.3 --pair-filter embedding --filter-model jina-code-embeddings:1.5b-last --filter-ollama-url http://localhost:11434 --filter-embedding-distance 0.4 --output radius-report
semclore detect ./A ./B --primary nicad-lcs --threshold 0.3 --pair-filter embedding --filter-model jina-code-embeddings:1.5b-last --filter-ollama-url http://localhost:11434 --filter-embedding-distance 0.4 --filter-embedding-backend chroma --filter-neighbors 50 --filter-search-ef 100 --output ann-report
```

Distance is **1 minus cosine similarity**, inclusive, in [0,2]. It is independent
of the primary's threshold and direction. Exact retrieval uses bounded matrix
blocks (`--filter-block-size`, default 128), avoiding a full N-by-N distance
matrix, but it still performs quadratic vector arithmetic in a self-query. Its
purpose includes providing a reference for approximate retrieval.

Chroma uses an explicitly configured cosine index and supplied vectors, with no
implicit embedding function or raw source documents. Default neighbor count is
50 and search effort is 100. It overfetches to compensate for ineligible hits,
then reranks retrieved vectors with local cosine and applies the distance gate.
A finite k limits retained neighbors even when many other vectors satisfy the
radius; increased search effort cannot remove this limit. Within-project queries
union directed neighborhoods and deduplicate unordered edges. A-to-B queries
search indexed B only. Exact results are recovered only when retrieval covers
all qualifying eligible neighbors, which HNSW does not promise.

Provider/cache options are shared with `ollama-cosine` unless overridden for the
filter. Identical compatible preparations share vectors across filter, primary
and secondary stages. An exact filter with the same provider/representation as
an Ollama primary retains its matches if the distance gate is at least
`1 - primary_threshold`. Other embedding gates are heuristics. Reports state
`preserves_primary_matches` and `approximate` explicitly.

## TOML and paths

```toml
[candidates]
strategy = "embedding"

[candidates.options]
embedding_backend = "chroma"
embedding_distance = 0.4
neighbors = 50
search_ef = 100
# Optional scratch backing storage, NOT a saved reusable source index:
# index_directory = "./ann-scratch"

[candidates.options.provider]
model = "jina-code-embeddings:1.5b-last"
base_url = "http://localhost:11434"
cache_directory = "./vectors"
```

A size configuration uses `strategy = "size"` and options `size_unit` and
`size_factor`. `none` and `bounds` accept no options. Inactive/unknown options
fail. Provider options follow the comparator's validation and model identity
rules. Relative TOML paths resolve beside the TOML file; CLI cache paths resolve
from the working directory. `--filter-embedding-cache ''` disables disk caching.
`extract` performs no candidate preparation or provider access.

## Timing and assessing scalability

JSON `statistics` includes the exact analytic eligible-pair count, generated and
pruned counts, actual primary comparisons, strategy guarantee, index manifest and
query direction. Counts do not require enumerating rejected pairs in advance.
HTML displays the candidate summary and phase timings.

`statistics.timings` records wall seconds, local process CPU seconds and invocation
counts for discovery/extraction, eligibility, index preparation, embedding
preparation, backend index build, query preparation/execution, candidate generation,
backend query, primary preparation/scoring, secondary preparation/scoring, report
assembly and total detection. Zero-work phases remain explicit. Nested phases are
inclusive and **must not be added together**. Generator advancement is timed
without leaving clocks running while the primary scores yielded pairs. Cheap
primary scoring is timed in batches rather than with two clock calls per pair.

Total detection excludes CLI argument/config loading and final JSON/HTML
serialization/publication. Local CPU excludes remote model-server CPU and energy.
Capture an external end-to-end clock and peak resident memory for performance
studies. Distinguish first embedding requests, vector-cache hits and reuse of a
built index; a warm vector cache does not mean the ANN index is already built.
Report candidate reduction together with retained exhaustive matches and labelled
positive recall. Speed alone cannot justify a heuristic that discards clones.
Small corpora may run slower with embedding/index setup than exhaustive text
scoring. Equal-size and dense-neighborhood workloads remain necessary controls.

## Candidate plugins

Entry-point group: `semclore.candidates`. A zero-argument factory returns an object
with `CandidateMetadata(id, version="1", api_version=1)` from
`semclore.candidates`, and these methods:

- `validate_config(options, primary_metadata, threshold)`: validate before source I/O.
- `build(target_units, context)`: prepare once and return an object exposing a
  `statistics` dictionary and `query(query_units=None)` iterator.
- `close()`: release owned state, including partial construction on failure.

The context supplies the shared run representation, hard pair policy, primary
metadata/threshold, phase timer, embedding session and provider options.
Query iterators return pairs of the original immutable `SourceUnit` objects;
self-query must return unordered edges once. Do not return copies, duplicate or
ineligible edges. The engine validates plugin output and fails on contract errors.
Use synchronous timer scopes; never keep a timer open across a generator yield.
Plugins are trusted in-process code. The separate comparator plugin API remains
unchanged.

## Other strategies worth considering

Token inverted indexes with proven overlap bounds are a useful next strategy for
compatible token comparators; they can prune more effectively than size while
preserving matches. MinHash/LSH is a plausible approximate strategy for token-set
similarity. Fingerprint/winnowing retrieval can serve textual-copy workloads.
They should remain separate plugins with explicit guarantees and recall/time
measurements. See the primary accounts of
[SourcererCC](https://arxiv.org/abs/1512.06448),
[MinHash/LSH](https://infolab.stanford.edu/~ullman/mmds/ch3n.pdf) and
[winnowing](https://www.cs.princeton.edu/courses/archive/spring05/cos598E/bib/p76-schleimer.pdf).
Chroma's [index configuration](https://docs.trychroma.com/docs/collections/configure)
and [query interface](https://docs.trychroma.com/docs/querying-collections/query-and-get)
describe the approximate top-k backend used here.

## Exact line identity

`--pair-filter identity` requires `--primary nicad-lcs --threshold 0` and accepts no
filter options. It indexes equality-checked tuples of comparison lines, preserving
every eligible zero-distance pair, including repeated occurrences and original
source locations. Language, root, alias and overlap rules still apply. Keep scoring at `--workers 1` when exact comparisons are inexpensive; combine this
filter with `--extraction-workers` for CPU-intensive source preparation. Different normalisation or rendering choices still define
different comparisons. The default candidate strategy remains `none`.
