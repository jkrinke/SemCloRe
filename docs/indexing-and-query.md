# Indexing and querying

Detection now has two explicit phases. Index construction owns prepared target
snapshots and search structures; queries retrieve candidate pairs, which the
primary comparator then scores against its inclusive threshold. Retrieval never
replaces the primary decision. Secondary comparators enrich accepted pairs.

```text
Target B -> extract/normalize -> SourceIndex -------------------+
                                                               |
Query A -> extract/normalize -> candidate retrieval -> primary -> accepted pairs
                                                    secondary -> extra scores
```

With one root, the index is queried against itself. Each eligible unordered pair
is considered once by exhaustive search. With two roots, the second root is the
target and the first root supplies queries:

```sh
semclore detect ./project-A ./project-B --primary levenshtein --threshold 0.85 --pair-filter bounds --output a-in-b
```

`--file` uses the same architecture with whole-file snapshots. The default
`--pair-filter none` exhaustively enumerates eligible pairs. Other strategies
retrieve fewer candidates; see [candidate filtering](candidate-filtering.md).
Between-project approximate retrieval runs A-to-B only. A top-k limit therefore
has directional semantics even though the final comparator is symmetric.

## In-process reuse

`semclore.indexing.build_index(target_units, strategy, context)` constructs a
`SourceIndex` from already extracted, normalized `SourceUnit` snapshots. The
engine uses this API internally. Advanced callers can retain it across sequential
query batches:

```python
from semclore.indexing import build_index

# target_units, queries_a and queries_c contain prepared SourceUnit snapshots.
# strategy comes from load_candidates; context is a CandidateContext owning the
# pair policy, primary metadata/threshold, timers and shared EmbeddingSession.
with build_index(target_units, strategy, context) as index:
    for queries in (queries_a, queries_c):
        for left, right in index.query(
            queries, representation=context.run.config["representation"]
        ):
            # Score this candidate with the prepared primary comparator.
            pass
```

Call `index.query()` for self-query. Consume a query before starting another;
concurrent queries are not supported. External query snapshots must declare the
same representation as the index. Occurrence IDs must be unique across batches
and target/query roots must satisfy the chosen pair policy. Source snapshots
must be constructed through the same extraction/normalization pipeline.
This is an internal Python API, not a stable saved-index format.

Target sorting, vectors and ANN construction are reused. New query texts are
embedded incrementally; previously seen texts share vectors. The caller owns
and closes the shared embedding session after closing all its indexes. Sessions
retain query vectors until closed, so a long-lived server would additionally need
an eviction policy. Model digest or dimensionality changes are rejected.

Corpus-dependent comparators need their own preparation semantics: the current
CLI fits TF-IDF on the full selected corpus, including both roots. Retrieving
fewer candidates does not refit TF-IDF on the survivors. A future standalone-query
API must explicitly decide whether to freeze target-only corpus statistics.

## Identity and persistence boundary

Reports include an index manifest with representation settings, extractor
versions, tool/Python versions, target count/content fingerprint and embedding
model name, digest and dimensions where applicable. It describes this run;
`persistent` is currently false. CLI runs still discover both roots and close
index resources at completion. There is no separate save/load or `index` command.

An optional Chroma directory is scratch backing storage. Each build creates a
fresh owned collection and deletes that collection when closed; existing unrelated
collections are untouched. This is not a reusable persisted SemCloRe index.
The SQLite embedding cache already persists vectors independently.

A future durable format must store target snapshots/locations and extraction,
normalization, candidate and comparator versions alongside retrieval structures.
It needs stable corpus namespaces, snapshot-aware physical alias handling,
model pins, checksums, invalidation/rebuild rules and atomic publication. Current
run-scoped occurrence/root identifiers and device/inode identities must not be
assumed stable across machines or later filesystem snapshots. Loading just an
ANN graph would not meet these requirements.

## Relation to CCFinderX

CCFinderX provides reusable preprocessing caches and separate file groups for
between-group detection. This supports the general separation of preparation
from comparison. Its documented workflow does not establish an arbitrary durable
method-query API; the design here should be assessed on its own requirements.
See the [author's CCFinderX tutorial](https://github.com/jbanaszczyk/CCFinderX/wiki/Tutorial-of-ccfx).
