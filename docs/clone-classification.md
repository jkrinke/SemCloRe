# Optional clone-type classification

Use `--classify-clones` to annotate each accepted pair with exactly one of `T1`,
`T2`, `T3S`, `T3M` and `T3W`. Classification is off by default and does not replace
the primary threshold or affect secondary scores.

```sh
semclore detect ./project --profile blind --primary nicad-lcs --threshold 0.3 --classify-clones --output classified-report
semclore detect ./A ./B --primary levenshtein --threshold 0.85 --pair-filter bounds --classify-clones --output classified-between
```

It works with candidate filters, embeddings, method/file modes and source omission.
TOML uses `[comparison] classify_clones = true`; CLI `--no-classify-clones` overrides
that setting. `extract` accepts the shared option but does no classification.

## Version 1 rules

Classification always uses the **original full method or file**, including a method's
signature even when detection selects `--scope body`. It uses its own lexical
representation, independently of detection normalization, call preservation,
rendering and the primary/secondary comparators. This prevents blind normalization
or a high embedding score from determining the type label.

| Label | Rule, applied in this order |
| --- | --- |
| `T1` | Same language; identical original token sequences after ignoring comments and formatting |
| `T2` | Same language; identical sequences after additionally replacing identifiers by a common marker and literals by typed markers |
| `T3S` | Remaining pairs with normalized token similarity ≥0.70 |
| `T3M` | Remaining pairs with similarity ≥0.50 and <0.70 |
| `T3W` | Remaining pairs with similarity <0.50 |

Type-2 normalization is blind, not binding-aware: repeated identifier mappings do
not have to be consistent. Call names are also abstracted. Literal values are
ignored within lexical categories (strings, numbers, booleans, null-like values);
changing a numeric literal into a string is not exact Type-2 equality. String
interiors remain opaque, so spaces and comment-looking text inside strings are
retained for Type-1. Operator boundaries are preserved. Python block markers retain
indentation structure while permitting changes in indentation width. Full-file
parser context prevents an enclosing class/block from leaking into an extracted
method's token sequence. Cross-language pairs are never labelled `T1` or `T2`.

For Type-3, let L be the exact longest common subsequence length of the two
Type-2-normalized token sequences, and a/b their token counts. Similarity is
`L / max(a,b)`; two empty sequences have similarity 1. Order and repeated tokens
matter. An exact bit-parallel LCS computes the score without a dense pair matrix.
This is a separately versioned classification metric, not the primary score.

The strength boundaries follow BigCloneBench's 70% and 50% bands. Because this
option has only three Type-3 labels, `T3S` combines the benchmark's strong and
very-strong bands. This is **not** an implementation of BigCloneEval's complete
line/token classification pipeline: that tool supports several shared-syntax
measures and uses both line and token similarities in its recommended setting.
See the [official BigCloneEval documentation](https://github.com/jeffsvajlenko/BigCloneEval/blob/master/ReadMe.md#minimum-similarity).

A `T3W` label describes low structural similarity among detector-accepted pairs.
It cannot distinguish weak textual clones, semantic clones and false positives;
it does not establish shared functionality or functional equivalence. These are
operational annotations, not independent validation that a reported pair is a clone.

## Reports, costs and dependencies

When enabled, each JSON pair additionally contains:

```json
{
  "clone_type": "T3S",
  "classification_similarity": 0.82
}
```

Exact T1/T2 pairs report classification similarity 1. `run.config.classify_clones`
records selection. `statistics.classification` documents the classifier version,
basis, formula and bands; `statistics.clone_types` contains counts for all five
labels, including zeros. The HTML pair table adds a Clone type column. With the
option off, pairs retain their previous shape and no classification counts are
added. Omitting source from reports still permits classification from the in-memory
original snapshots.

Preparation detaches grammar tokens once per input file and slices them for each
eligible unit; accepted pairs alone receive classification scores. Additional
storage includes original and normalized token streams per unit. Timings expose
`classification_preparation` and `classification_scoring` wall/local CPU seconds
and call counts; preparation is nested in discovery/extraction, and scoring in the
query phase. As with other phase clocks, nested times must not be summed.

Classification needs the selected language's installed Tree-sitter grammar,
including for raw Python/file mode. Install `.[parsing]`; unsupported arbitrary
`text` files fail clearly rather than receiving invented lexical labels. No extra
network or embedding requests are made. File mode requires clean syntax: an error
aborts classification rather than silently discarding raw-file comparisons.
Method mode retains the existing parser recovery/boundary policy. Use the usual
extraction diagnostics to assess coverage.
