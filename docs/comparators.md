# Primary and secondary comparators

Select the decision comparator with `--primary ID` (aliases `--primary-comparator`
and `--measure`). Add reporting comparators using repeated `--secondary ID` (alias
`--secondary-comparator`). TOML uses `comparison.primary`, `comparison.secondary`,
and `comparison.threshold`; `comparison.measure` is a primary alias. The default
primary is `line-lcs`. An omitted threshold uses its calibrated default for
the selected structural/functional target and effective representation. No secondary is selected
by default. IDs must be distinct, and the primary cannot also be a secondary.

```sh
semclore detect ./project --file --primary edit-distance --threshold 20 --secondary levenshtein --secondary line-lcs --secondary token-jaccard
```

Distance gates use `score <= threshold`, including equality. Similarity gates use
`score >= threshold`. Scores retain their native direction/range without inversion.
Secondaries have no thresholds and never change acceptance. Each qualifying JSON
pair has `primary_score` and a `secondary_scores` mapping containing every selected
secondary. Metadata appears in `run.comparators`. A zero score is a real measurement.

All selected comparator configurations and the primary threshold are validated before
scanning. The primary prepares the eligible corpus and scores all eligible pairs.
Secondary preparation starts only after accepted pairs exist; with no accepted pairs,
no secondary is prepared or scored. Corpus-independent comparators prepare only
participating units. Corpus-dependent measures receive the full eligible corpus,
preserving TF-IDF-like semantics across primary thresholds. Each secondary then scores
every accepted pair. Errors or invalid scores fail the run rather than omit a score or
manufacture dissimilarity. Input read/tokenization failures produce explicit diagnostics
and a partial report over remaining units, with exit 3.

This policy applies to both implemented file and method units. The report uses `units`,
not a method-only record collection.

## Built in comparators

| ID | Meaning | Direction |
| --- | --- | --- |
| `exact` | 1 for equal comparison text, else 0 | Similarity [0, 1] |
| `edit-distance` | Unit-cost Unicode-character Levenshtein distance | Distance ≥ 0 |
| `levenshtein` | 1 − edit distance / maximum length | Similarity [0, 1] |
| `line-lcs` | Twice exact-line LCS length / sum of line counts | Similarity [0, 1] |
| `nicad-lcs` | (Maximum line count − exact-line LCS length) / maximum line count | Distance [0, 1] |
| `token-jaccard` | Set Jaccard over Unicode word runs and individual punctuation | Similarity [0, 1] |
| `char-ngram-dice` | Set Dice over character n-grams; positive `n`, default 3 | Similarity [0, 1] |
| `tfidf-cosine` | Raw token frequency × smoothed log inverse document frequency, normalized to unit length | Similarity [0, 1] |
| `ollama-cosine` | Cosine of prepared Ollama embeddings | Similarity [−1, 1] |
| `openrouter-cosine` | Cosine of prepared OpenRouter embeddings | Similarity [−1, 1] |

Character edit measures and `nicad-lcs` select RapidFuzz when installed (`backend = "auto"`), or
accept `backend = "python"|"rapidfuzz"`. Explicit unavailable backends fail. Embedding
cosine similarly supports `cosine_backend = "auto"|"python"|"numpy"`. Implementation
versions are recorded. Other kernels use Python and reuse prepared representations.

TF-IDF uses Unicode word/punctuation tokens, raw term counts and
`idf(t) = log((1 + N) / (1 + df(t))) + 1`, followed by L2 normalization. `N` counts
unit occurrences, including duplicate texts; fitting uses the full eligible corpus
even as a secondary. No case folding, stop words or external corpus are implicit.
Empty vectors make cosine undefined and fail explicitly. The text set measures use
1 for two empty sets; normalized edit and line-LCS use 1 for two empty inputs.
`nicad-lcs` gives distance 0 for two empty line sequences and 1 when only one is empty.
N-grams use the whole nonempty text as one gram when it is shorter than `n`.

Character edit remains expensive on long files. Ollama embeds each distinct selected
text once, including when many occurrences share it. See the
[provider/cache configuration](manual.md#ollama-configuration) for bounds and identities.

## NiCad-style LCS distance

NiCad's published near-miss criterion bounds the unmatched-line fraction in
**each** fragment. If their line counts are `m` and `n`, and their longest common
subsequence has length `L`, the two conditions are `(m-L)/m <= t` and
`(n-L)/n <= t`. For nonempty inputs these are equivalent to:

```text
nicad-lcs distance = (max(m, n) - L) / max(m, n)
clone iff distance <= t
```

This independent implementation adds that criterion without a NiCad dependency.
The existing `line-lcs` instead returns Dice similarity `2L/(m+n)`. For equal
line counts the distance is `1 - line-lcs`; unequal counts matter: `a\nb` versus
`a\nb\nc` has Dice similarity `0.8`, but NiCad-style distance `1/3`, so it fails
a distance threshold of `0.30`. This penalizes containment more strongly than Dice.
The definition and NiCad's separate bounded-LCS optimization are described in
[Cordy and Roy's NiCad experience paper](https://doi.org/10.1016/j.scico.2011.11.002);
the [upstream implementation](https://github.com/CordyJ/Open-NiCad/blob/main/src/tools/clonepairs.t)
also documents the two-fragment criterion.

```sh
semclore detect ./project --primary nicad-lcs --threshold 0.30 --profile comments --secondary line-lcs
semclore detect ./project --file --primary nicad-lcs --threshold 0.20 --profile layout
```

The comparator has only the optional `backend = "auto"|"python"|"rapidfuzz"`
setting under `[measures.nicad-lcs]`. Auto uses the installed RapidFuzz LCS kernel,
otherwise a standard-library rolling-row dynamic program. Explicit unavailable
RapidFuzz fails configuration validation. Prepared line sequences are reused per
distinct text, and backend/version metadata is reported. The Python kernel takes
`O(m*n)` time and `O(min(m,n))` working space, in addition to prepared lines.

Both LCS comparators split the selected comparison text with `str.splitlines()`
and match whole lines exactly, including repeats, order, indentation and blank
lines. Comment stripping, layout and identifier/literal normalization remain
explicit representation choices. This is a scoring criterion, not full NiCad
compatibility: NiCad also pretty-prints code, strips surrounding line whitespace,
omits certain brace/indent marker lines, applies fragment limits and source
containment filters, and uses rounding/tolerance in its decisions and output.
SemCloRe retains its own extraction, representations and exact inclusive thresholds.

The score is always the complete, unrounded distance, including rejected pairs
when called directly and accepted pairs when used as a secondary. NiCad's
threshold-dependent bounded-LCS rejection is not used to manufacture a replacement
distance. This keeps scores suitable for secondary reporting and threshold sweeps.

## Normalization and file units

### Selective call-name preservation

`--preserve-calls none|capitalized|all` (TOML `[representation] preserve_calls`)
controls which recognized call-site identifiers are exempt from blind/consistent
renaming. It defaults to `none`, preserving existing normalized text and default
fingerprints. Active policies have representation version 3 and distinct cache
fingerprints. Other options, including literal abstraction, remain independent.

`capitalized` preserves ASCII A–Z initial call names; `all` preserves every
recognized call name. For example, blind normalization with `capitalized` changes
`WRITE_INT_FIELD(value)` to `WRITE_INT_FIELD(ID)` instead of `ID(ID)`. Method or
function declarations and non-call uses of those same names still normalize.
For member calls only the final callee name is preserved; receivers normalize.
Preserved names do not consume consistent-identifier sequence numbers.

Call roles come from language syntax, not capitalization followed by an opening
parenthesis in raw text. Python uses the standard-library AST alongside its
tokenizer; other languages use the Tree-sitter lexical adapter's call annotations.
Comments, strings and declaration names cannot accidentally become call sites.
Simple/qualified/member calls and common generic calls are supported. Constructors,
complex computed callees and function-pointer expressions do not have a universal
cross-language preservation rule. The policy does not resolve bindings, expand
macros or prove two callees equivalent. Calling a variable may preserve its name
at the call site while its declaration normalizes; comparison text is not intended
as executable output. Unsupported or malformed Python call syntax fails explicitly.

Retaining operation names can reject some otherwise similar pairs, and can also
lose matches when a clone renames those operations. Choose it for the intended
clone relation and validate thresholds on disjoint development data.

### File units and other representation options

`--file` bypasses extraction and treats each complete decoded source file as a unit.
Method size bounds do not apply. Raw/layout profiles support any selected text file;
directory discovery defaults to recognized source extensions. `--include` patterns
can select other text files. Two roots imply between mode unless a mode is explicit;
physical self-comparisons are excluded, including hard-linked aliases. Symlinks are
not followed. Each unit keeps original text and hashes apart from normalized text.

Profiles are presets; explicit options override them. Layout normalizes line endings,
trailing horizontal whitespace, empty lines, and common indentation. Comment removal
is independent and does not remove blank lines unless layout is also selected.
Identifier modes are `none`, `blind` (`ID`), and `consistent` (`ID1`, `ID2`, ...).
Literal normalization uses typed `STR`, `NUM`, `BOOL`, and `NONE` placeholders.
Consistent mapping starts fresh per unit: per file in file mode, per method in method
mode. Keywords and punctuation survive. No binding/scope resolution is claimed.

Lexical transforms use Python tokenize or full-source Tree-sitter spans for the other
eight languages. Strings and docstrings survive comment removal; formatted strings
are preserved or replaced as complete literals. CRLF/CR outside edits survive when
layout is disabled. Unknown lexical languages fail before transformation; there is
no regex comment-removal fallback.
Use `--no-include-source` to omit original and comparison text from the JSON report.

## Plugin contract

Installed distributions advertise zero-argument factories under `semclore.measures`:

```toml
[project.entry-points."semclore.measures"]
length-distance = "example_plugin:LengthDistance"
```

```python
from semclore.models import MeasureMetadata


class LengthDistance:
    metadata = MeasureMetadata("length-distance", "distance", 0, None)

    def validate_config(self, options):
        if options:
            raise ValueError("No options accepted")

    def prepare(self, corpus, context):
        return self

    def score(self, left: str, right: str) -> float:
        return abs(len(left) - len(right))

    def close(self):
        pass
```

`prepare` receives `Snippet(id, language, text)` records and a context with resolved
config/diagnostics/statistics and a cancellation event. It can return a separate prepared object with `score` and `close`.
Metadata declares ID, API version (1), implementation version, native direction/domain,
symmetry, and `corpus_dependent`. Scores must be finite and in-domain. Version 1
requires symmetry. Expensive plugins prepare representations once and reuse them in
the two-text scoring interface. Future bounded batches will preserve scalar semantics.

Only selected factories are loaded. Duplicate selected IDs and built-in collisions
are errors; unrelated broken plugins do not prevent scans. Plugins are trusted Python
code. Pair scoring remains scalar with streamed candidate iteration; expensive
preparation is batched and Ollama vectors can be persisted. Each successfully prepared
object is closed even when scoring fails. An implementation that fails during prepare
must release its own partially opened resources.
