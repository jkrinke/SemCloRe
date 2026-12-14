# Developer guide

This guide describes the product implementation and how to maintain it. The
command line and report schema are described in the [manual](manual.md); comparator
extensions are described in the [plugin guide](comparators.md).

## Contributing fixes

Read `AGENTS.md` and the README before starting. Check the working tree, target
branch and relevant pull requests. Start bug fixes with a minimal failing
regression using synthetic source. For a defect found in an external evaluation,
include the exact product commit or package hash and the settings that reproduce
it. Use a fresh product snapshot to qualify the fix and preserve sealed study
snapshots.

## Pre-PR review

Before submitting a product PR, prepare a UTF-8 review packet with the focused
product diff, relevant synthetic test code, and the results of the checks you
ran. The review sends this packet to the configured Ollama Cloud provider. Keep
credentials, benchmark data and unrelated changes out of the packet.

With the `opencode-review-v2` skill installed, run the following command. Replace
the skill and packet paths with their locations on your machine. Use the local
OpenCode configuration that provides the model selector.

```sh
python3 /path/to/opencode-review-v2/scripts/run_review.py /path/to/packet.txt \
  --model 'opencodex/ollama-cloud/deepseek-v4.1-flash:1017' \
  --provider-config "$HOME/.config/opencode/opencode.json"
```

Verify findings against the diff and address actionable issues before submitting
the PR. If the invocation fails or returns unusable output, report the failure
and the incomplete review to the person who requested the PR. Submit the PR once
the review completes and actionable findings have been addressed.

## Architecture

```text
CLI arguments / explicit TOML
            |
            v
validated DetectionConfig
            |
            v
file discovery -> bounded source snapshots -> optional Tree-sitter analysis
            |
            v
immutable SourceUnit + independent comparison text
            |
            v
target index -> query candidate retrieval -> primary prepare/score -> acceptance
            |
            v
secondary prepare/score -> optional clone types / model validation -> reports
```

| Module | Responsibility |
| --- | --- |
| `cli.py` | Arguments, stdout/stderr routing and exit statuses |
| `config.py` | Closed TOML schema, CLI precedence, origin-relative paths and early validation |
| `models.py` | Source records, comparator metadata/protocols and mutable per-run context |
| `engine.py` | Snapshots, inclusion policy, candidate iteration, comparator ownership and publication |
| `extraction.py` | Grammar loading, diagnostics, named callable/body ranges and lexical token roles |
| `c_crlf_splices.py` | Removable, atom-validated C/C++ CRLF string-splice parser view |
| `include_whitespace.py` | Removable, byte-aligned C/C++ include-newline grammar compatibility |
| `empty_macro.py` | Removable C/C++ empty-function-macro newline compatibility with full-file, conditional and opaque-atom validation |
| `java_underscore.py` | Explicit byte-aligned underscore identifiers without Java version inference |
| `rust_try.py` | Explicit byte-aligned try!-macro compatibility without edition inference |
| `rust_whitespace.py` | Removable Rust macro-gap parsing with original-coordinate node wrappers |
| `csharp_conditional.py` | Removable C# constructor-initialiser batches retaining all conditional arms |
| `cpp_friend.py` | Removable non-leading C++ friend definition retry preserving original keyword tokens, syntax and spans |
| `cpp_pointer_array.py` | Removable C++ pointer-array allocation retry with original punctuation leaves and context validation |
| `cpp_comma.py` | Removable, independently validated C++ comma-expression compatibility for selected controls, returns, conditional branches and parenthesised binary/pointer operands |
| `python_dialects.py` | Explicit Python 2.7 CST roles and host Python 3 syntax validation |
| `python_whitespace.py` | Optional Python token spacing and relative block layout |
| `normalization.py` | Shared lexical edit planning and source-layout normalization |
| `rendering.py` | Opt-in C/C++/Java syntax-to-line representation and line filtering |
| `measures.py` | Built-in kernels, plugin loading, native-domain score validation and thresholds |
| `validation.py` | Native System One decisions, rubric identity, bounded requests and consensus |
| `decision_providers.py` | Hosted decision model contracts, routing and response provenance |
| `classification.py` | Original-source lexical clone types and exact normalized-token LCS |
| `indexing.py` | Reusable target index, representation validation and run manifest |
| `candidates.py` | Hard eligibility, sorted size/bound windows and exact/Chroma retrieval |
| `embeddings.py` | Shared provider ownership and incremental query-vector preparation |
| `parallel.py` | Bounded spawn workers for built-in CPU primary scoring; fitted state remains corpus-wide |
| `timing.py` | Inclusive wall/local CPU phase clocks |
| `ollama.py` | Bounded provider transport, batching, identity checks and local embedding cosine |
| `openrouter_embeddings.py` | Bounded hosted embedding requests, cache identity and local cosine |
| `cache.py` | Versioned SQLite vector storage, checksums and inspection/clearing |
| `calibration.py` | Exact lookup of packaged defaults and model digest enforcement |
| `html_report.py` | Offline report generation with inert JSON and source inserted as text |
| `bundle.py` | Versioned gzip JSONL shards, disk record spools, manifest commit and incremental reader |

Parser grammar imports and optional numeric backends are delayed until needed.
Merely importing the package, listing comparator IDs or constructing arguments
must not scan source or contact a model server.

`engine._detect` coordinates private stages for configuration, source extraction,
primary comparison, accepted-pair annotation and report assembly. `_DetectionSetup`
groups validated services; `_SourceCorpus` shares the same source occurrences and
their comparator views. Stage helpers retain their existing timing and cleanup
boundaries: primary scoring owns its prepared comparator and index, annotation owns
secondary preparation, and `detect` owns the shared embedding session. These helpers
are implementation details, not a new public evaluation or runner interface.

Bundle detection uses disk-backed pair and diagnostic sinks, then generates unit
records directly into shards. It does not build a full report JSON string or an
additional unit-record list. Annotation passes update the pair spool in place;
iteration is repeatable and preserves every accepted pair occurrence. A final
manifest rename commits publication only after all shards have closed and been
hashed. See the [bundle contract](manual.md#streamed-result-bundles) for bounds,
incomplete-run handling and the source/index memory that remains resident.

See [index/query architecture](indexing-and-query.md) and
[candidate contracts and timing](candidate-filtering.md) for the retrieval API.
Install `.[dev,parsing,performance,indexing]` to exercise real Chroma tests; they
skip when that optional dependency is absent.

## Contracts that must survive changes

### Original source and coordinates

Read each source occurrence once through a bounded open handle, retaining physical
file identity from that handle. Decode strictly, then express all parser/report
byte ranges in UTF-8. Never substitute Python character indices for UTF-8 byte
offsets. `original_bytes_hash` describes the file as read; `source_hash` describes
the original decoded unit re-encoded as UTF-8. Normalization creates separate text.
Report line coordinates count original LF bytes for methods and whole files.
An inclusive `end_line` identifies the final included byte's row; `end_point_line`
identifies the exclusive end point. Bare CR and Unicode separators do not advance
these coordinates. Physical/nonblank line statistics keep their separate contracts.

Method collection and method-unit assembly index original UTF-8 LF positions once
per source instead of repeatedly scanning prefixes. Compact fixed-width offsets
bound index storage; sources without methods avoid the method index, and whole-file
units compute scalar endpoints once. Python indentation has a separate
CR/LF index; reported rows and byte columns still use LF alone. Unit assembly also
caches the physical raw-byte hash and indexes source lexical spans for per-unit
selection. These caches live only for the current source. They preserve original
bytes, unit/representation identities and normalizer error boundaries; physical
hashes must not substitute for the UTF-8 hashes of decoded unit slices.

`layout_literals="preserve"` selects Python source normalization version 6. Its lexical
adapters shield retained multiline literal atoms during layout and restore exact
original contents afterwards, without exposing temporary markers in comparison
text. Explicit literal abstraction still takes precedence. This default applies
when layout is enabled and literals are retained. It requires an explicit detection
threshold and rejects other languages whose opaque regions may lack complete
literal boundaries. Syntax rendering has a separate representation contract.
Explicit `normalize` retains historical fingerprints; inactive policies are also
omitted from fingerprints. Reports record either selected policy when layout is
enabled. Raw mode and explicit literal abstraction retain historical identities.
The default change is incompatible for retained-literal layout.

Syntax rendering indexes directive and protected-literal/comment intervals once
per unit, then checks containment by binary search. Prefix maximum ends retain
the former linear lookup's semantics for nested or overlapping supplied spans.
This bounds lookup work on generated C/C++ sources with many `#line` directives;
it does not expand macros, select conditional branches or change comparison text.
The renderer's representation version and fingerprints are unchanged.

`python_whitespace="canonical"` selects normalization version 7 and requires layout,
Python source rendering and an explicit detection threshold, including with literal
abstraction. It tokenizes after lexical edits with complete retained string atoms
shielded, then emits one space per token boundary, LF logical lines and four spaces
per relative block depth. Python 2 uses its pinned native tokenizer with tab-stop
indentation; host Python uses `tokenize`. Comments are independently retained or
removed. The default `source` field is omitted from fingerprints and effective
representation mappings so existing identities and thresholds remain unchanged.

Tree-sitter nodes are temporary. `Analysis`, `MethodRegion` and `LexicalSpan` detach
data from tree lifetime. Token spans must be nonoverlapping, and literals/comments
must remain opaque. Method boundaries include attached definition syntax according
to each adapter. Reject uncertain error-overlapping boundaries instead of repairing
source by regex. An enclosing parse error may legitimately exclude an apparent method.

C/C++ adapter version 3 parses `CRCRLF` as two terminators through a byte-aligned
view (`LFCRLF`), avoiding a grammar bug that absorbs following code into a
preprocessor directive. Extraction, rendering and classification use the same
adapter parse entry point. Source slices, literals, hashes and reported LF-based
line coordinates always use the original snapshot. Tree-sitter row coordinates
in this view must not be used for reporting. The comparison-line format and
threshold catalogue are unchanged; the adapter identity records the extraction fix.

C/C++ include compatibility, introduced in adapter version 4, retries diagnosed `preproc_include` nodes whose
complete paths/comments are followed only by spaces/tabs and a line end or EOF.
The pinned grammars require an immediate newline there. The isolated
`include_whitespace.py` helper maps only that suffix to LF bytes in the parse view,
preserving length and every other byte. It requires a directive-line prefix,
using tree-classified leading comments, and leaves explicit error subtrees,
incomplete paths, non-whitespace suffixes and escaped preceding newlines alone.
The original snapshot supplies all literals, directives, hashes and LF-based
coordinates; parser-view rows cannot become reporting rows. No macros or
conditional branches are evaluated. Clean/upstream-fixed parses bypass the retry.
Remove the helper, import and single retry call site when replacement grammars
pass the include regression and negative controls directly. Keep the CRCRLF
view, provenance identities and unrelated error handling when retiring it.

C++ adapter version 5 additionally handles recognised parenthesised comma
initialisers in otherwise clean `for` statements. `cpp_comma.py` detaches offsets
and requires every original error to lie in an eligible initialiser. It validates
the original comma-separated components in one native C++ expression-statement
batch; the authored wrapper never becomes extraction or comparison evidence.
Statement/lambda contexts and uncertain assignment targets are excluded. Failed
validation returns to the original diagnostics rather than repairing the source.

Only after validation does a byte-aligned parser view use a binary separator in
place of the selected comma tokens to avoid the grammar's fold-expression
ambiguity. Consumers still read commas from the original snapshot. The replacement
must be error-free and match every independently validated original token span
and lexical/call role, plus the original loop, initialiser and control-field bounds.
A mismatch reparses the original view. Full and validation trees are released
between stages; component validation is batched and diagnostic coverage uses
indexed disjoint intervals. Extraction, rendering and classification share this
entry point. Normalisation/rendering formats and thresholds are unchanged.
Clean/upstream-fixed parses bypass the helper. Retire its import and isolated
prepare/parse call site when replacement grammars pass the comma regressions and
negative controls directly, retaining include compatibility and provenance.

C# adapter version 3 accommodates complete, flat conditional constructor
initialisers. `csharp_conditional.py` uses failed native literal/comment spans to
shield candidate directives, then requires three independent native checks: a
batch of original directive lines with exact keyword bounds and Boolean conditions,
a batch of every original initializer arm in authored constructor wrappers, and a
whole-source skeleton with only those groups masked to whitespace. The skeleton
must place each group between one real constructor's parameters and body, with
no surviving initializer or second group in that header. Unrelated source errors
remain visible. Every arm must contain exactly one complete initializer plus
optional comments; wrappers must retain their exact authored body boundaries.

The returned lexical tree grafts all independently checked arms and original
preprocessor tokens onto that skeleton. It is an internal all-branches lexical
view, not an evaluated configuration or semantic compilation tree. The constructor
is collected once over its original full span. All argument calls, strings,
comments and directive conditions remain available for normalization/classification
in original byte order. Detached fragments carry original UTF-8 coordinates and
field roles; authored names/bodies never become source records or lexical evidence.
Native trees are released between batches. Probe count is four on success,
independent of constructor/branch counts; no configuration cross-product is built.

Recovery requires a complete else arm and does not handle nested header groups,
partial initializers or initializer fragments containing callable/statement
contexts. Any failed gate reparses the original source with original diagnostics.
Clean/upstream-fixed parses bypass the helper. Retire its module, import and C#
retry call site after a released grammar passes the positive/negative regressions
and all-branch population checks directly. Dependencies, representation formats
and numeric thresholds remain unchanged; adapter identity records the coverage fix.

Opt-in `java_underscore_identifiers` compatibility has adapter version 1 and
representation version 10. Like the independent Rust policy, inactive settings are
omitted from historical fingerprints and public records. The Boolean request flows
through configuration, direct/serial/spawn factories, source normalization, syntax
rendering, classification and unit/bundle provenance. Java source and syntax
rendering are supported with an explicit threshold; Python/Rust source-policy
combinations fail fast. This is not a compiler source-level validator.

`java_underscore.py` visits exposed single-byte underscore tokens outside native
literal/comment atoms. A same-width parser-only identifier is accepted only with
an entirely clean parse and matching ordinary identifier spans. Unlike the Rust
error-only retry, active Java mode also checks clean underscore_pattern variable
declarations, ensuring declarations and references normalize consistently. Modern
unnamed-pattern/lambda-parameter contexts are left to the original parser; no Java
version is inferred. Larger identifiers, numeric separators and escaped spellings
are untouched. All source names/tokens come from original bytes, and unrelated
errors restore exact original diagnostics. Native node validation ends before
fallback allocation. Syntax renderers must carry the same policy as their supplied
extractor, including the isolated constructor context path. Retire the helper only
after independently qualified grammar coverage, retaining the explicit setting,
provenance and fingerprint contracts while the compatibility policy exists.

Opt-in `rust_try_macro` compatibility has its own adapter version 1 and selects
representation version 9. Inactive settings are omitted from both fingerprints
and public representation/unit records, preserving existing defaults and cache
identities. Configuration, programmatic validation, serial/spawn parser factories,
classification reparsing and unit/bundle provenance carry the same Boolean choice.
It requires Rust/source rendering and an explicit detection threshold; it is not
a full Rust edition validator or an inference of declared source provenance.

`rust_try.py` shields native literals/comments and opaque macro token trees, then
retries diagnosed `try!` call names with a same-width parser-only identifier.
A complete clean parse and matching original macro-name bounds are mandatory.
Native nodes are scoped/released before retry or fallback. Default macro-gap
compatibility can run on the same view, with its original-coordinate wrappers.
All downstream token/source reads use original bytes. A remaining error restores
the original parse and exact diagnostics rather than claiming partial repair as
complete. Retire the helper and call site only after a separately qualified grammar
update; retain explicit setting/provenance contracts and fingerprint separation
while the compatibility policy exists.

Rust adapter version 3 accommodates the whitespace grammar rules proposed in
upstream tree-sitter-rust PR297 without downgrading the released grammar to that
PR's older base. `rust_whitespace.py` retries only error-bearing trees, removing
ASCII whitespace between `macro_rules` and `!`, or `$` and an ASCII metavariable
name, in a parser-only view. Native literal/comment spans shield matches. A clean
retry must expose each edited atom at its exact original bounds with the expected
`macro_rules!` or `metavariable` type. Other errors retain original diagnostics.

Unlike the byte-aligned C/C++ views, this view is shorter. Its private node wrapper
maps every start/end byte back through an indexed gap map before extraction,
normalisation or classification can slice the source. At a removed gap, an ending
node maps before the whitespace and a starting node maps after it. Native row,
text and arbitrary node APIs are intentionally unavailable on wrapped nodes;
report lines still count original LF bytes. Original whitespace within a macro
atom remains present in source slices and classification tokens. Existing clean
sources bypass this adapter and retain their token contracts. The failed native
tree is released before retry, and candidate checks return before fallback parse
so temporary node handles cannot retain rejected trees. At most one compact retry
and one original fallback are needed, independent of macro count.

This helper does not expand macros, change editions, accept legacy `try!`, remove
comments or support Unicode/comment-separated gap targets. Retire the helper,
import and Rust retry call site after a released grammar passes the regressions
natively; independently qualify its token shapes and original representation
identities before updating the dependency. The product's dependency, source
normalisation versions and threshold catalogue remain unchanged by this adapter.

Python Tree-sitter adapter version 3 maps bare CR to LF in its byte-aligned parse
view, keeping CRLF pairs intact. All Python modes share that view, including
classification reparsing. Method indentation context follows CR and LF boundaries;
reported lines/columns retain their original LF-based contract. Source hashes,
byte spans, literal contents and normalization fingerprints use the original
snapshot/representation rules. Existing sealed snapshots remain unchanged.

Explicit Python dialects validate a complete source before extraction. A dialect
failure remains an error diagnostic, but recover mode can retain methods inside
independently validated top-level statements. Preserve complete enclosing syntax,
original indentation and a valid leading future-import prelude; never validate a
dedented method in isolation or repair an incomplete import. Invalid enclosing
statements exclude their nested methods. Whole-file units remain unavailable and
strict mode aborts. Tentative Python 2 recovery roles supply only the syntax view;
strictly validated statement roles replace them inside admitted regions. Pass
detached roles to classification reparsing so invalid surroundings are not
strictly revalidated after methods have already been admitted. Python dialect
adapter versions 5 (Python 2) and 2 (Python 3) version this coverage change and
explicit-dialect fingerprints; unset-dialect identities remain unchanged. Python 2
uses Parso 0.7.1 with caching disabled; keep its grammar/version identity in reports
and normalization fingerprints. Traverse CST children directly in source order;
Parso's linked-leaf traversal repeatedly searches sibling lists and becomes
quadratic for wide expressions. A single tree walk collects leaves and call
roles before detaching spans, preserving lexical output and adapter identity.
CST roles supply Python 2 lexical edits and call
preservation, avoiding the host Python 3 tokenizer/AST. The Tree-sitter syntax view
masks Python 3 reserved identifiers at their original byte positions. Never use
that view for source slices, names or hashes. Python 3 uses the host AST grammar;
metadata records the exact implementation/version. Unset dialects must preserve
historical defaults and fingerprints. See [dialect semantics](manual.md#python-source-dialects).

The opt-in `python3-then-python2` policy resolves a complete source before native
analysis. Only whole-source Python 3 syntax rejection permits a Python 2 attempt;
all later failures keep the selected profile. The engine and extraction workers
keep concrete parsers under separate keys, use the selected configuration for
normalization and classification, and record actual syntax attempts in an
informational source diagnostic even when no units result. Both rejection reasons
remain errors; partial recovery uses Python 3 only. Incomplete bundle spools retain
attempt records on strict/resource aborts. Policy normalization version 8 fingerprints
both concrete representations and parser identities; units carry their effective
native representation. Unset/explicit modes keep their old records and fingerprints.
See [fallback semantics and provenance](manual.md#python-dialect-fallback).

Python 2 adapter version 6 also marks CST-identified `exec` keywords. The pinned
Tree-sitter grammar restricts exec operands to a name or string; its byte-aligned
view uses a unary expression to expose complete valid operands and original
method boundaries. This view never executes code or supplies comparison text.
Classification restores each complete original four-byte keyword rather than
reading the shorter syntax-view token. Literal/comment interiors remain opaque;
Python 3 and unset-dialect parsing are unchanged.
The unary view preserves method boundaries and token order, not exec operand AST
fields: `exec code in globals, locals` appears as a comparison/expression list.
Do not infer execution semantics or namespace operand boundaries from that tree;
the Python 2 CST remains the authority for dialect roles and validation.

Python 2 adapter version 7 also supplies eight-column tab stops to Tree-sitter.
Its scanner adds eight per tab; for affected leading-whitespace prefixes only,
the view uses whole tabs and residual spaces, padded with leading form feeds
which reset the scanner's column. Each prefix retains exactly its original byte
length. CST string spans protect literal interiors, including continued strings;
other bytes, source slices and comparison text still come from the snapshot.
The same parse entry point serves extraction and classification, preserving the
correct block structure even where the old scanner reported no syntax error.
Python 3/unset parsing and their fingerprints remain unchanged.

Python 2 adapter version 8 also restores the `<>` token omitted by Parso 0.7.1's
tokenizer despite its grammar accepting that operator. Private grammar instances
wrap both token entry points: parsing consumes `_tokenize_lines`, while canonical
layout and indentation protection consume `_tokenize`. Only adjacent OP tokens
with original contiguous positions and no intervening prefix are combined; the
first token's start and prefix remain unchanged. The print-function grammar uses
the same adapter. Do not mutate Parso's global cache or replace source text with
`!=`: literal/comment contents, source slices and byte/LF ranges remain original.
Python 2 and fallback fingerprints include this adapter identity; Python 3/unset
identities and normalization version numbers remain unchanged.

Lexical edits use original byte coordinates and are applied in reverse order.
Python tokenizer character positions have their own explicit conversion. Layout
runs after lexical edits. The renderer consumes the same lexical plan so identifier
and literal semantics cannot drift silently between representations.

### Python grammar for 1.1

The parsing extra and tested requirements use a
[Python grammar fork](https://github.com/jkrinke/tree-sitter-python/commit/9cae2084a66d068f6541df13902ede47a0cc75f1)
identified in extraction reports as `0.25.0+semclore.1`. It backports the
[starred-expression fix](https://github.com/tree-sitter/tree-sitter-python/commit/652c52c5e659d29f73d5bff7e42ceee559d00bc0)
onto the 0.25.0 release. Tree-sitter CLI 0.25.9 generated the parser. The
change lets a star in an expression consume its full operand, including the
multiplication in `return *[None] * 3, *items`.

To retire this fork, run `tests/test_reported_grammar_cases.py` and the full
suite with an official release. Verify extraction in the default and explicit
Python dialects, the multiplication subtree, and rejection of malformed operands.
Update both dependency pins and remove the Python-specific audit substitution
and count check. While the fork is pinned, CI audits the upstream 0.25.0 base
for published advisories.

### TypeScript and TSX grammar for 1.1

The parsing extra and tested requirements pin the same commit of the
[temporary grammar fork](https://github.com/jkrinke/tree-sitter-typescript/commit/7b739cce275ce46762510e296a2cd18578db0783).
Its Python distribution identifies itself as `0.23.2+semclore.1` in extraction
reports. It incorporates upstream changes for import types as array elements
and generic-call type arguments, literal ampersands in JSX text, and type-only wildcard
re-exports. The fork commit records all four upstream revisions and their
corpus tests. Both generated parsers use tree-sitter-cli 0.24.4.

To retire the fork, qualify an official grammar release with
`tests/test_reported_grammar_cases.py` and the full suite. Update both dependency
pins and remove the fork-specific audit substitution. The substitution checks
published advisories for the upstream 0.23.2 base because pip-audit skips direct
URLs. It cannot assess the additional fork patches.

### C# warning directives at end of file

C# adapter 4 retries a final `#pragma warning restore` or `disable` when the
native directive has a hidden recovery error and its exposed tokens are clean.
A single LF is added to the parser input. A clean retry projects node endpoints
back to the original EOF. If the retry still has errors, restore the original
parse before considering constructor recovery. Retire the pragma adapter when
a released grammar passes the EOF, source-fidelity and malformed-input tests.

### Comparison and plugins

A `Snippet` exposes only occurrence ID, language and comparison text. Plugins must
not depend on parser node types or reread mutable source files. `prepare` owns
expensive representation construction; `score(left, right)` supplies a complete
finite number in the declared native domain. The engine validates results and
never converts plugin failures into dissimilarity.

A comparator instance belongs to one run. If `prepare` raises, the plugin must
release resources acquired before returning. After successful preparation, the
engine closes the prepared object even when scoring fails. There is no implicit
recovery from missing secondary scores.

Only primary acceptance creates edges. Secondaries cannot alter those decisions.
A corpus-dependent secondary receives every eligible occurrence; otherwise fitting
TF-IDF only on participants would make scores depend on the primary threshold.
A corpus-independent secondary can prepare just participating units. Do not merge
duplicate occurrences even when their prepared text/vector is shared.

The plugin API version is 1. Current comparisons require symmetric measures.
Selectively load entry-point factories; listing IDs must not import arbitrary plugin
implementations. Third-party plugin code runs in-process and is trusted code.

### Embeddings and cache identity

Only explicitly selected embedding preparation may contact a provider. Always name
the model, refuse redirects and truncation, bound request/response bytes and retries,
and validate every returned vector's count, dimension, finite values and nonzero
norm. Pair scoring is local. A model tag is mutable: a discovered digest or explicitly
immutable identity is needed for persistent cache reuse, and packaged model defaults
must enforce their expected digest before embedding.

Cache keys qualify text, endpoint, model identity, plugin version, representation
and vector-affecting options. Batch size/concurrency schedule requests rather than
change vector semantics. Preserve the source representation identity when making
unrelated changes; syntax keys include renderer version, brace style and filter.
If transformation semantics change, consider a version/fingerprint update rather
than silently consuming old vectors.

Embedding preparation verifies a discovered model digest again after all batches,
including cache-only preparation, before persisting new vectors. Verification
failure aborts and clears prepared vectors; no newly fetched rows are committed.
Cache keys include an identity-check revision to avoid reusing rows created before
this safeguard. Checks at these boundaries cannot detect a transient change that
has already been reverted by the server.

The SQLite connection stays on its owning thread. HTTP workers return ordered
results; the consumer validates/writes cache rows. Checksums protect serialization,
not vector semantics, so provider validation still runs on cache hits. All handles
and workers close on success and failure. Cache/database files are runtime state,
not source-distribution content.

### Decision-model annotations

Native decision validation is a separate post-detection stage, using Ollama's
`/v1/systemone` and a required `decision` capability, or OpenRouter's native
Decisions endpoint with explicit supported models and exact response identities.
Each hosted model selects one upstream with fallbacks disabled. JEV alone uses
two-decimal rounding tolerances; other admitted models use the stricter precision
checks. Model-specific byte bounds are operational limits, not token estimates. Remote weight digests
and loaded contexts cannot be verified; unsupported context/digest guarantees fail
configuration. It is not a comparator and
has no chat/generate fallback. Preserve primary edges and all independent secondary
and clone-type evidence. Keep original versus comparison source explicit; never
send primary scores or computed types to the reviewer. Custom instructions are
literal text and provider state is minimal JSON. No generated rationale exists.

Ordered criteria are part of the effective prompt fingerprint. Validate full
probability distributions, choices, token usage and model identities; do not turn
errors into negative decisions. Keep uncertainty distinct from rejection. Combine
multiple model judgments by agreement, without averaging their probabilities.
Document domain calibration limits. Deduplication is ordered and run-scoped;
model/prompt/representation identities would be necessary for persistent reuse.

Preparation is lazy when no primary pairs exist. Submit bounded work, group it by
model to avoid GPU load thrashing, preserve input text, and close executors on
failure. Shared `HTTPClient` transport has a per-operation cancellation label;
embedding contracts remain unchanged. See [validation details](pair-validation.md).

### Reports and failure behavior

Public configuration redacts configured secrets and credential-bearing URLs.
Original source normally remains in reports; omission removes original/comparison
text while retaining identifying metadata. HTML must keep JSON inert and insert
source/path strings using text operations. Do not introduce external assets or
execute source snippets.

Read/decode/parse failures can produce a partial report; comparator/provider
failures abort publication. Grouping describes connected edges, not transitive
similarity. Stage all output payloads before replacement. Each output file is
atomically replaced, but JSON and HTML are not a multi-file transaction. Keep the
CLI's status 3 precedence over the optional clone-gate status 4.

### Packaged threshold defaults

The catalog is runtime configuration. Match the effective normalization, scope,
measure/model and call policy exactly; unsupported settings need an explicit
threshold. Retain model pins. Defaults describe operational similarity, not proof
of equivalence or universal performance.

The clean product's catalog contains only identities, transformation settings,
cutoffs and model pins needed at runtime. It retains opaque catalog-origin IDs for
provenance, but does not include evaluation statistics, result tables or source
corpora. Changes to catalog metadata
must leave all numeric defaults and matching identities unchanged.

## Development environment

From the product root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install '.[dev,parsing,performance]'
.venv/bin/python scripts/check.py
```

The check command runs Ruff formatting/lint, mypy, Bandit, tests with branch coverage
and dependency consistency. The combined coverage gate is 93%. Ordinary tests use
local fixtures and a fake HTTP service; an external provider is not required.
Node, when available, additionally executes the HTML review harness.
Chromium or Google Chrome, when available on PATH, additionally checks report layout
at desktop and mobile widths using synthetic long source lines and paths. The grammar
extra is needed to run the complete extraction suite rather than skip optional cases.

`tests/fixtures/methods.json` contains authored boundary expectations.
`tests/method_fixtures.py` derives expected byte spans from unique slices, independently
of the production parser. Retain fixture uniqueness checks when extending languages.
Comparator/property, HTTP/cache failure, Unicode-coordinate and end-to-end tests
cover behavior beyond parser output alone. Keep meaningful invariants rather than
copying implementation details into tests.

To explicitly run the live-provider test, replace `MODEL_NAME` with an installed
embedding model and select the actual endpoint:

```sh
SEMCLORE_TEST_OLLAMA_MODEL=MODEL_NAME SEMCLORE_TEST_OLLAMA_URL=http://localhost:11434 .venv/bin/python -m pytest tests/test_embeddings.py -m live -v
```

This command sends source snippets to that provider. It is optional and separate
from the offline checks. Local assurance does not establish that hosted CI or
all supported interpreter/platform combinations have run successfully.

## Local Ollama system test

Run the optional managed end-to-end suite on Linux:

```sh
.venv/bin/python scripts/system_test.py
```

The runner downloads the versioned Ollama Linux archive into
`~/.cache/semclore/system-test`, extracts and launches it without modifying a
system installation, and binds its server to a free loopback port. It sets a
separate `OLLAMA_MODELS` directory and pulls `all-minilm:22m` and
`laya:322m-multilingual-bf16` explicitly. The decision model is chosen as a small
CPU-compatible native decision model; see [Laya on Ollama](https://ollama.com/library/laya).
Ollama is stopped at the end, including its model-runner process group. A later run
reuses the cached binary and model weights. `--clean` removes that cache before and
after the run; use `--ollama-version`, `--embedding-model`, `--decision-model` or
`--cache-dir` to select other explicit inputs.

The system test requires Linux x86-64 or ARM64, `zstd` and GNU tar with zstd support,
network access to Ollama's distribution and model registry, and disk/RAM sufficient
for the archive and selected models. Inference may be slow without GPU acceleration. The check downloads software and
model weights intentionally, but it does not call a hosted inference API. The Ollama
package is obtained from its [official Linux download endpoint](https://ollama.com/download/linux).
The script checks the archive layout and the running version, but does not verify
the archive against an independently published checksum.

The suite creates a three-file synthetic fixture and checks lexical comparison,
functional-target embedding scores and native decision annotations. The embedding
and decision digests are read from the isolated registry after pulling, then pinned
in the generated run configs and reports. Thresholds exist only to force smoke-test
paths; they say nothing about accuracy or suitable project settings. Reports are
retained in `~/.cache/semclore/system-test/reports/` unless `--clean` is selected.
No external benchmark corpus is downloaded or added to this product repository.
This command is deliberately excluded from GitHub Actions and the offline
`scripts/check.py` suite. It does not replace fake-transport tests or establish
model quality.

## GitHub PR checks

Both workflows run for pull requests and pushes to `main`, not feature-branch
pushes or tags. This avoids running the same PR change twice. Manual dispatch and
weekly schedules run the full checks. Superseded runs are cancelled per workflow
and ref.

A shared change-scope workflow uses the complete PR diff (or the pushed commit
range), including both sides of renames. Changes exclusively to README, AGENTS or
Markdown files under `docs/` run a whitespace check and the aggregate gates. All
other changes, including examples, dependencies and workflows, run the code checks.
Empty diffs run code checks conservatively. Missing history or scope failures fail
the gate. Scheduled/manual runs bypass the prose-only shortcut.

The `assurance` workflow divides work as follows:

| Job | When | What it checks |
| --- | --- | --- |
| `quality` | Code changes, scheduled/manual | Python 3.13 full assurance with coverage, wheel/sdist build, Twine metadata and installed CLI smoke test |
| `python (3.11)`, `(3.12)`, `(3.14)` | Code changes, scheduled/manual | Tests on the other supported Python versions |
| `tested-pins` | Code changes, scheduled/manual | Tests with pinned dependencies, including Chroma |
| `indexing` | Code changes, scheduled/manual | Tests with freshly resolved optional runtime dependencies |
| `audit` | Code changes, scheduled/manual | Pinned dependency vulnerability audit with the exceptions below |
| `portability (macos-latest)` and `(windows-latest)` | Weekly and manual only | Python 3.12 tests with parsing and acceleration dependencies |

Formatting, lint, typing, security checks, coverage and packaging run once, in
`quality`, rather than on every Python version and again with pinned dependencies.
Portability regressions may therefore be discovered after a PR merges. Before a
release, dispatch both workflows on the intended source ref and wait for success:

```sh
gh workflow run assurance.yml --ref main
gh workflow run codeql.yml --ref main
```

The aggregate jobs named `assurance` and `codeql` run even when dependencies fail
or are skipped. They require successful scope detection and every job expected
for that scope. Missing outputs, failures, cancellations and unexpected skips
fail the gate. Intentional skips only pass for prose-only or non-portability runs.
Workflow-level path filters are deliberately avoided so required checks can report
on documentation PRs.

The `codeql` workflow analyzes Python and JavaScript/TypeScript separately. It does
not upload to GitHub code scanning. Each job preserves its SARIF results as a
`codeql-LANGUAGE` workflow artifact for 14 days, including when a findings check
fails. Download artifacts from the workflow run's summary page. They can include
source paths and snippets.

`python scripts/check_sarif.py DIRECTORY` checks the downloaded SARIF locally.
It fails for high/critical security findings (numeric security severity at least 7),
or non-security findings with effective level `error`. Lower-severity findings
remain in the artifacts for review. Suppressions do not bypass this gate. Missing,
malformed or unsuccessful analysis also fails. A successful CodeQL process alone
does not satisfy the findings gate.

### Required-check configuration

The required checks on `main` are **`assurance` and `codeql`**, associated with the
GitHub Actions app. Keep PR requirements, strict/up-to-date checks, administrator
enforcement and the force-push/deletion restrictions. Branch protection is a live
GitHub setting; editing YAML does not update it.

When deploying this workflow design to another repository, first let both aggregate
checks succeed on the workflow-change PR. Then replace the old per-job required
checks with these two names before merging. Do not leave the old matrix checks
required: intentional skips and the removed Python 3.13 matrix entry could
otherwise block merges. Inspect current protection before updating it so unrelated
settings are preserved, and verify both workflows again on the merged `main`.

Dependabot continues to propose weekly Actions and pip updates. Artifact retention
remains 14 days; it was not the main cost driver. These changes reduce duplicate
compute and expensive runner use without changing account budgets or spending caps.

### Temporary dependency-audit exceptions

The audit excludes these four advisories for pinned `chromadb==1.5.9`. The advisory
records listed no fixed release when reviewed on 2026-10-30. This is a scoped
operational exception, not a claim that Chroma is vulnerability-free:

| Advisory | Affected server capability |
| --- | --- |
| [PYSEC-2026-311](https://github.com/pypa/advisory-database/blob/main/vulns/chromadb/PYSEC-2026-311.yaml) | Unauthenticated code execution through remote model configuration |
| [PYSEC-2026-3814](https://github.com/pypa/advisory-database/blob/main/vulns/chromadb/PYSEC-2026-3814.yaml) | Authenticated code execution through collection updates |
| [PYSEC-2026-3815](https://github.com/pypa/advisory-database/blob/main/vulns/chromadb/PYSEC-2026-3815.yaml) | RBAC permission checks omit resource scope |
| [PYSEC-2026-3813](https://github.com/pypa/advisory-database/blob/main/vulns/chromadb/PYSEC-2026-3813.yaml) | Cross-tenant collection access |

SemCloRe uses an embedded local Chroma client with caller-supplied vectors and
`embedding_function=None`; it does not expose a Chroma HTTP server or configure
remote model code. That usage is the basis for retaining these exceptions.
The repository owner should review them with every Chroma update and dependency
refresh, and before any server/remote-embedding integration. Remove each exception
once an applicable fixed release is adopted. Audit failures for other advisories
remain blocking; do not replace these entries with a blanket ignored audit failure.

The audit also temporarily excludes four advisories affecting `orjson==3.13.0`,
a dependency of optional Chroma. On 2026-12-11, no fixed release was available.
These exceptions apply only to the listed advisory IDs:

| Advisory | Risk |
| --- | --- |
| [PYSEC-2026-4403](https://github.com/pypa/advisory-database/blob/main/vulns/orjson/PYSEC-2026-4403.yaml) | JSON object key substitution from hash collisions |
| [PYSEC-2026-4404](https://github.com/pypa/advisory-database/blob/main/vulns/orjson/PYSEC-2026-4404.yaml) | Heap overflow when serializing strings followed by numbers |
| [PYSEC-2026-4405](https://github.com/pypa/advisory-database/blob/main/vulns/orjson/PYSEC-2026-4405.yaml) | Use-after-free when decoding a released memoryview |
| [PYSEC-2026-4406](https://github.com/pypa/advisory-database/blob/main/vulns/orjson/PYSEC-2026-4406.yaml) | Heap overflow when serializing nested arrays |

SemCloRe uses Chroma locally and does not directly call orjson, but this does not
establish that its dependencies cannot exercise affected operations. The exception
accepts residual risks including process crashes, data exposure and possible code
execution; embedded use does not eliminate them. Avoid the optional Chroma backend
when this risk is unacceptable, especially with untrusted input. Review these
exceptions on dependency updates and remove them when a fixed release is adopted.
Other advisories remain blocking.

## Build and installation checks

```sh
.venv/bin/python -m build
python3 -m venv /tmp/semclore-install
/tmp/semclore-install/bin/python -m pip install 'dist/semclore-1.1.0.dev0-py3-none-any.whl[parsing,performance]'
/tmp/semclore-install/bin/semclore --version
/tmp/semclore-install/bin/semclore measures
python3 -m venv /tmp/semclore-source-install
/tmp/semclore-source-install/bin/python -m pip install 'dist/semclore-1.1.0.dev0.tar.gz[parsing,performance]'
/tmp/semclore-source-install/bin/semclore --version
/tmp/semclore-source-install/bin/semclore measures
```

Use the artifact's actual version/filename if changed, and a new temporary path
when an existing environment should be retained. Build both the wheel and source
distribution. Inspect their contents: the wheel needs runtime modules and the
packaged catalog; the source distribution also includes manual, examples, tests
and developer tooling. Neither artifact should contain local virtual environments,
source corpora, vector caches, generated reports or Git metadata.

Run installed CLI checks from a directory outside the checkout so editable paths
cannot hide missing package files. Check both method detection and parser-free
file mode, packaged default resolution, JSON/HTML output and all requested
secondary scores. If comparing a compact runtime catalog with its source, resolve
every entry and compare identities, thresholds and model pins rather than file hashes.

## Release preparation

Choose semantic versions when preparing a release: increment MAJOR for incompatible
changes, MINOR for backwards-compatible features and PATCH for fixes. During
development, retain the current development version across PRs. The owner
selects the next product release target during release preparation. Use PEP 440 development
notation in Python metadata and update `pyproject.toml` and
`src/semclore/__init__.py` together when that target changes. Preserve existing tags
and published artifacts; create releases or tags only when requested.

Representation schema versions and cache fingerprints advance independently when
transformation semantics change. A development version alone does not pin source;
locked studies must retain exact source commits or package snapshots and hashes.

Before public distribution, confirm permission to release the included
contributions under the [MIT License](../LICENSE). Verify that the wheel and
source distribution contain the licence text and declare `MIT` in their package
metadata. Choose the public release version, confirm dependency availability and
run checks on the target platforms. Review the distributed source, examples
and package contents for local project references and private material. Publish
the first release from the standalone SemCloRe repository. Confirm the intended
commit, tag and package artifacts before publishing.
Use verified author and licence information and report hosted CI results only
for checks that ran.

## Extraction process boundary

`parallel_extraction.py` owns spawn workers, an allowlisted `SourceSettings`
snapshot and bounded, discovery-ordered batches. Parsers are process-local and
persistent. Both serial and worker paths use `engine._extract_batch`; only detached
units, diagnostics, counters and optional classifier token sequences cross back.
Do not send comparators, providers, credentials or the accumulated corpus into
workers. Keep scheduling settings outside the representation identity.

`tests/test_parallel_extraction.py` compares real-spawn and serial output across
grammars, constructor syntax rendering, source errors, aliases and classification,
and checks queue bounds and failure propagation. Candidate tests compare the
identity index with the exhaustive metric oracle. Performance evidence belongs
in the independent study, not this repository.

The extraction pool is fully joined before `parallel.score_batches` starts a scoring
pool. Combined-mode tests cover this lifecycle boundary, corpus-wide TF-IDF fitting,
constructor rendering, classification, independent configuration precedence and
failure cleanup. Both scheduling controls stay outside representation fingerprints.

### C/C++ ordinary-string CRLF splices

The native grammar consumes only CR in a backslash/CRLF string continuation.
`c_crlf_splices.py` starts at diagnosed native ordinary-string openers, finds the
original closing quote under phase-two splicing, and validates all original
spliced atoms in one native fragment batch. This handles recovery that truncates
a string at its first physical newline. Escaped quotes, even backslash runs,
prefixed strings and complete atom boundaries must survive that independent proof.
A full-source parser view then replaces backslash/CR with space/backslash, leaving
all byte widths and LF positions fixed. Every consumer reads original opaque
literal contents; parser padding must never become comparison or classification
text. Require a clean full tree and every expected original literal bound, or
restore the incoming parser tree/diagnostics. Original clean parses bypass this
repair, including upstream-fixed grammars. No full compiler validity is claimed.

The failed full tree is released before fragment validation, and the batch tree
before retry allocation. Three native parses on success are independent of the
number of affected strings. Include-whitespace compatibility runs first; other
unrelated errors remain diagnosed rather than composing arbitrary repairs. Raw
strings, character literals and preprocessor token bodies are opaque and outside
this repair. C adapter version5 and C++ version6 identify the changed coverage.
Remove the isolated helper and its single extraction hook once released grammars
pass the original-literal/token/span, renderer/classifier, negative and package
qualification controls without it. Dependencies and representation formats do
not change with this grammar compatibility fix.


### C++ pointer-array allocations

`cpp_pointer_array.py` recognises a diagnosed star/array tail immediately after a
clean truncated `new_expression`. Discovery detaches original offsets and token/
context signatures, then releases the failed tree before a full retry. Only plain
star bytes become spaces in the byte-aligned parser view. Accept it only when the
whole tree is clean, the original type prefix and expected `new_declarator` bounds
match, and all outside tokens and syntax retain their original roles and bounds.
A node wrapper exposes each omitted original star as a punctuation leaf for
rendering and classification. No synthetic text becomes source or comparison data.

The hook follows comma compatibility and precedes empty-macro discovery's outer
retry. Unrelated failures and unsupported fragmented recovery remain diagnosed; this does not
introduce general partial-repair composition. Clean native parses bypass it.
Remove the isolated module and extraction hook when a released grammar passes the
original-token/span/role, negative, renderer/classifier and package controls
unaided. C++ adapter 11 pins changed coverage; C and release metadata are unchanged.


### Non-leading C++ friend definitions

`cpp_friend.py` handles an exact rejected `friend` token after a complete return
type and before the declarator of a concrete definition in a non-local class,
struct or union. Its equal-width `inline` placeholder is parser-only: original
`friend` bytes supply rendering, normalization and both classifier sequences.
The retry keeps every byte/LF coordinate and changes no source occurrence or hash.

Discovery detaches function/class bounds, type/declarator/body fields and all
outside syntax/token/opaque-atom signatures. Release the failed native tree before
retrying. Require a clean full retry, the same fields/scope and a keyword at the
exact original position; otherwise release it before reparsing the original.
Missing tokens, unrelated errors, duplicates, global/local definitions and friends
inside opaque text remain outside the repair. Clean native parses bypass it.

The hook follows existing pointer-array compatibility; the outer empty-macro
retry can reuse it without recursive discovery. It does not enable arbitrary
partial-repair composition. Remove this module and hook once released grammars
pass the original-token/span/role, negative, renderer/classifier and installed
package controls unaided. C++ adapter 12 identifies this recovery's coverage.
The recovery establishes syntax and source ranges. It does not check symbol binding
or compiler type validity.

An extracted friend definition needs its original class when syntax rendering
reparses it. The engine supplies the immutable source and exact UTF-8 member range
only for full-scope C++ methods containing friend text. The renderer first keeps
its ordinary standalone fast path. On failure, it verifies the exact slice, a
clean full-source parse, complete non-local class-member bounds and the original
non-leading friend keyword. Traverse only that selected member with its original
offset; enclosing declarations never become comparison text. Missing, mismatched,
partial, literal-only or invalid global contexts cannot authorise rendering.
This original-context rendering boundary remains necessary even after an upstream
grammar fix; remove the keyword workaround independently of that boundary.


### Paired-parenthesis C++ comma recovery

`cpp_comma._recovered_statement_plan` accepts only a return/expression statement
with one native missing `)` and one rejected original final `)`. Native opaque
atoms and complete byte coverage identify the balanced original outer group.
The missing token must be at its first outer comma. Delimiter nesting protects
call/subscript/initializer commas; template arguments stay outside this path.
Every original native failure still has to fit a disjoint accepted plan.

These plans share `_Plan`, the single native fragment-validation batch and the
full-file retry with existing complete-group compatibility. Independently parsed
components establish token bounds/roles and reject obvious non-assignable targets;
no original syntax token is inferred from the damaged tree. Only outer comma
bytes change to the existing binary separator in a parser view. Candidate owner,
group, outside-field and token signatures must match; consumers read original
commas and delimiters. Failed or unrelated cases retain original diagnostics.

Only error-bearing branches are visited during paired-error discovery. Native
nodes remain local to preparation/checker scopes and are released before fragment,
retry or fallback allocations. C++ adapter 13 identifies this recovery's coverage.
Remove the compatibility module and hook when released grammars pass original-token/span/role,
renderer/classifier, negative, lifetime and package controls unaided.

### Paired-close conditional alternatives

C++ adapter 14 extends paired-parenthesis discovery only to a returned conditional
alternative. A failed comma tree can truncate the alternative and its enclosing
conditional nodes at the first comma. `_conditional_alternative` follows only a
linear alternative chain with present, clean conditions and consequences. Original
opaque atoms and balanced delimiters establish the complete group; no delimiter
is inserted or deleted. The existing independent component batch still validates
all assignments and token roles before the full-source parser-view retry.

`_Plan.surrounding` stores detached guards for each conditional and the return:
expected original complete bounds, alternative fields, untouched child contexts
and original prefix signatures. The retry must satisfy every guard as well as
normal group signature validation. Truncated native ancestor ends are not treated
as complete source boundaries. Plans remain tree-free, share the existing batch,
and release failed native trees before subsequent parses. Source rendering,
normalization and classification continue to read original comma bytes.

Retire this extension with the isolated comma compatibility call site only when
replacement grammars pass its authored regression and negative controls directly.
C extraction remains unchanged. Study consumers must declare the 13->14
extraction transition and attest accepted conditional-alternative plans instead
of assuming whole-return owner shapes.

### Native-clean sized-return friend keyword roles

C++ adapter 15 corrects a native-clean `type_identifier` spelling `friend` at the
end of a sized return type. `cpp_friend.sized_friend_keyword` requires a complete,
error-free function header for a definition or complete declaration in a non-local
class body, a sized prefix made of native signed/unsigned/short/long tokens, and
the exact reserved keyword bytes. It does not create syntax or validate C++ type
binding. Fields, ordinary aliases and opaque atoms do not qualify.

C++ analysis and comma/pointer/friend retry signatures use the same language-aware
lexical policy. Other adapters keep their original policy. The classifier must
also exclude this known keyword from its fallback for grammar-specific identifier
leaves, or it would silently restore the erroneous identifier abstraction after
analysis removed it. No new lexical-span kind is introduced.

Mapped nodes supply original bytes and are compared by exact type/bounds rather
than object identity. Complete header roles stay stable across unrelated body
errors, so independent retry signature checks remain valid.

The renderer checks only top-level function/template headers for an ambiguous
sliced sized-return friend. It then requires the exact original class context,
just as for diagnosed non-leading friends. It never scans ordinary unit bodies
again for this detection or invents a class wrapper. Full-class/file rendering
keeps its existing path. A shared predicate prevents lexical analysis,
classification and context selection from disagreeing. Clean native analysis
still uses one parse and stores no tree in its detached results.

Retire the predicate and its scoped consumer guards when upstream grammar tests
produce the correct keyword role directly for these fixtures, retaining the
original-context contract for extracted friends. Representation/classifier
contracts and operational thresholds are unchanged; extractor identity 15 records
the corrected input roles. C6 is unchanged. Future study qualification needs a
fresh merged pin and a role-aware comparison audit, not an assumption that this
is only parse-status recovery.

### C/C++ empty function-macro line termination

`empty_macro.py` handles a native cross-line `preproc_arg` following an empty
function-macro parameter list and a nonempty space/tab gap. Discovery also runs
on clean trees because a whole following function can otherwise disappear.
It inspects native directive nodes outside opaque/error interiors, requires a
physical directive prefix and a single-physical-line header, and rejects escaped
preceding lines and nonempty tails. Native acceptance alone is insufficient for
multiline parameters, which can cross even unescaped LF or bare CR in the pinned
grammar.
Only gap bytes become LF padding; original source bytes and LF-based reporting
remain authoritative. C7/C++16 identify this coverage change.

Adjacent definitions can hide one another. Detach each batch's offsets/header
signatures, release its full native tree, and retry through `_parse_view` without
recursive empty-macro discovery. Every round must add new gaps. Before accepting,
require a clean whole tree, every planned empty definition with its original
name/parameters/bounds, all visible macro/conditional headers and real arm markers,
and every recognised opaque atom except the swallowed cross-line replacements.
Preserve headers rather than provisional parent paths: restoring a swallowed
`#else` or `#if` changes those paths legitimately. A phantom definition inside a
newly exposed literal cannot satisfy the final macro-node guard. Any failed guard
rolls back all batches and restores original diagnostics; no partial repair or
conditional selection is allowed.

The helper is isolated for removal once upstream grammars pass the authored
silent-loss, adjacent-directive, conditional, continuation, literal, negative,
span, role, serial/spawn and installed-package controls without it. Private repair
plan fields are implementation details; study audits must pin a new source/package
snapshot when adopting this adapter, rather than altering earlier snapshots.

Empty-macro discovery first requires the contiguous `define` keyword and a
horizontal byte followed by optional CR bytes and LF. These necessary byte
witnesses are a conservative superset, never parsing evidence. Their absence
bypasses a redundant native-tree traversal, especially when rendering individual
methods. The tail query matches only the final horizontal byte so long unrelated
whitespace runs remain linear to scan. All native header, literal and transactional
acceptance guards still apply.

### Fragmented C++ pointer-array statement recovery

C++ adapter 17 extends `cpp_pointer_array.py` with `_Split` plans for a complete
native one-identifier lambda capture followed by a real rejected semicolon. The
preceding complete `new_expression` type prefix and original pointer bytes locate
the allocation; no bracket search through arbitrary source text is used. The
merged declaration/expression/return must be a direct compound-statement child,
end in a second real semicolon, and contain an identifier-led following expression.
For-header and unbraced control scopes cannot authorise this split. Other errors
must still be covered by existing complete allocation plans or exact split errors.

Detach all plans and release the failed tree. A single native batch parses the
two original statement components in separate synthetic compound scopes. Only
allocation stars in first components are masked; following components are verbatim.
Require a clean exact-byte batch, one statement of each expected kind, and complete
component bounds. Detach every node/token bound and child-field role; release the
batch before allocating the full retry. Its two complete statement trees must
match those independent signatures in the same original compound scope. A single
sentinel replaces only the damaged merged-statement region in outside-structure
comparison; all other outside syntax and original tokens retain the earlier guards.
The full tree must be clean and match its parser bytes exactly or all work rolls
back. Existing complete-tail paths keep their two-parse fast path; independent
splits share one extra validation parse regardless of their count.

Synthetic wrappers never become extraction/comparison text. The existing original
star leaves and original-source byte/LF indexing still serve every consumer.
No partial repair composition or compiler/type validity is implied. Remove this
extension together with the isolated pointer-array module/hook when upstream
passes its fragment, statement-role, opaque-atom, lifetime, negative and installed
controls unaided. Research must freeze a new package/helper pin before adopting
the private `_Repair.splits` interface; old snapshots remain unchanged.


### Functional void-conversion comma operands

C++ adapter 18 extends the existing isolated `cpp_comma.py` hook to a native
`call_expression` whose function is the exact clean primitive keyword `void`.
Require one explicitly parenthesised argument and a direct return/expression
statement parent. Ordinary calls, other type spellings, multiple arguments and
other enclosing contexts cannot supply plans. The argument-list owner preserves
its delimiters; detached `surrounding` guards additionally bind the call's
arguments field, primitive keyword/prefix and enclosing statement/context.
Independent component validation and a clean whole-source retry remain mandatory.
Every original native error must still fit a disjoint accepted group.

The parser view changes only validated original comma bytes to the existing
binary separator. Original source supplies rendering, normalisation,
classification, hashes and byte/LF spans; no cast or call wrapper is emitted.
Plans contain no native handles and share the existing single fragment batch.
Failed retry checks release all nodes before reparsing original bytes. Native-clean
parsers bypass discovery. Remove this extension with the comma module/call site
when released grammars pass the authored positive, negative, context, lifetime,
original-role/span, renderer/classifier and installed-package controls unaided.
C7 remains unchanged. Study consumers must freeze a fresh source/package and
qualify the declared Cpp17->18 coverage transition; old study snapshots must
not be edited.


### Brace-initialised C++ pointer arrays

C++ adapter 19 extends the isolated pointer-array compatibility helper. A failed
multiplication-shaped tree must start at a complete allocation prefix and end
with a false lambda containing a complete one-name capture and a real brace
group. The body must contain a single error or a single expression with a
missing final semicolon. Detach that exact diagnostic range and the original
capture and initializer token signatures. A missing semicolon contributes no
original byte. When an opaque literal covers an error wrapper, take its token
type from the intact child at the same bounds.

The existing whole-source retry masks only pointer stars. Require the original
array declarator and initializer-list field at their exact bounds, the same
tail token types, roles and bytes, and unchanged surrounding syntax. The
wrapper restores the stars for consumers. Clean sources bypass discovery and any
failed gate restores original diagnostics. Retire this extension with the
pointer-array helper when the native grammar passes the regression and fidelity
controls unaided.


### Unbraced C++ if declarations

The narrow `cpp_unbraced_if.py` extension recognises an exact native error
over a primitive type between a clean condition and a complete apparent
expression statement. Every original error must match a disjoint plan. An
isolated batch validates each original declaration with one plain variable
declarator. The full-source retry adds only one pair of parser braces around
each declaration and must agree with the batch on the declaration's structure.

An outline of the remaining native tree binds child order, field names and
original byte coordinates. It guards surrounding control flow and `else`
binding. The returned tree projects offsets back to original bytes and hides
the synthetic block and braces. Consumers see the original declaration
directly in the consequence field.
Failed validation returns the original diagnostics. Remove the isolated module
and hook once a released grammar passes the positive, rollback and fidelity
controls. C++ adapter 20 identifies the coverage change.


C++ adapter 22 also uses this helper for a classic `for_statement` body.
The actual closing parenthesis delimits the header, including when that
header has no condition. The detached plan records the owner kind and
body field. The outline preserves the original initializer, condition,
update and all header punctuation. Only a validated declaration can
replace the erroneous body slot. An adjacent `if` consequence may share
the same validation batch.

### Local C++ for-macro recovery

The explicit profile uses one diagnosed call to an unconditional, unique
same-file function-like macro. Record the exact definition and call before
building a detached parser view. The expanded header must form one classic
for statement alone and in context. Reject branches, directives affecting the
binding, dependent macros, unknown tokens, ambiguous method boundaries and
changes to existing method regions. A failed comparison projection retains
the original diagnostic. Ordinary parser entry points retain their identity.

The projected loop owns the original invocation tokens and the original
body. The renderer reads only the immutable method slice. Verify complete
atom coverage, including retained directive and literal atoms, before
building comparison text. The representation fingerprint versions this
profile separately. Keep the provenance and comparison text detached from
parser lifetimes and worker boundaries. Clone classification uses an
independent token path and is unavailable for this profile.

Consistency mode uses extractor policy `consistent-local-for-v6` and
normalization version 18. Both the single-call and batch routes require direct
loop macros. Each original diagnostic must independently bind to a call before
a batch can enter the dual-view role proof. The indexed-body retry preserves
the receiver and index-list spans in both views before deriving identifier
roles. The separate assignment retry preserves the target, operator and value
fields of the original expression statement. The separate left-shift retry
preserves the receiver and every operator/value span in source order. The
mixed fused retry remains an original-spelling path.
Keep substitution token origins alongside the parser-only header spelling. Both
mapped views must independently prove the native role of every copy of each
original argument. A single addition or subtraction of an integer from an
identifier is supported when each expanded copy is an exact binary expression
with the same complete operand and operator spans. Checking the full expression
prevents an unparenthesised substitution from reassociating with header tokens.
Definition-owned identifiers are excluded because they could capture a
surrounding name without a checked binding. Only the original
argument spans enter the method's shared lexical edit plan. The ordered list
of definition digests binds each call to its original definition. A recovered
method with one call retains its single-call comparison text even when a batch
recovers other methods in the same file. Unsupported roles or shapes roll back
to native diagnostics for the entire source. Original-spelling recovery and
its provenance keep their current identities.

The opt-in extractor version 2 also validates a single literal forwarder
to a direct local loop header. Resolve both definitions at the original
call, then substitute outer arguments before binding the target formals.
The callee may not itself be an outer formal. Both substitutions share the
existing token and expansion bounds. No further expansion is attempted.
The original-call projection and comparison representation remain the
same. Version 2 reported the opt-in extractor policy `local-for-v2`.
Unit provenance identifies the repair that actually ran. Direct recoveries
keep `direct-local-for-v1`. Forwarded recoveries use
`forwarded-local-for-v1` and add the second original definition span and hash.

Extractor version 3 adds `type-alias-local-for-v1` under the run policy
`local-for-v3`. When a direct header contains a single free, locally defined
macro, resolve its object-like definition at the original call using the same
logical-directive guards as the function-like definitions. The supported
replacement tokens spell `long long` or `long long int`. Exclude keyword
macros and any token that would trigger a further macro rescan or capture a
formal. The original source supplies both recorded definition spans and hashes.
The expanded tokens enter only the detached parser view. The comparison
representation and older unit-policy identities remain the same.

Extractor policy `local-for-v4` also accepts a bounded batch of separate
for-macro invocations. Discovery shares the original native tree. It
requires a bound first diagnostic and uses the existing binding checks
for each call. The plans are detached before parsing, ordered by original
offset and applied together. Reparse the full view and independently
each recovered method. A failed view or token check retains all original
diagnostics. Recovered methods own their own comparison and provenance,
and earlier methods retain their regions. The unit policy
`batch-local-for-v1` lists each invocation's original definition evidence.
The run's comparison representation still uses the original source tokens.

Extractor policy `local-for-v5` adds a retry when an ordinary batch fails.
A unique subscript error with a native call, receiver and index list can
bind the diagnostic to the exact end of that call. Only whitespace may
separate the pieces. The existing binding checks still apply. Verify
that the receiver starts the loop body and owns the original index span
in the full parser view and independently in the recovered method.
Record those source ranges on the invocation. A failed proof retains
the original analysis.

Extractor policy `local-for-v6` tries a fused assignment after the ordinary
and indexed batch paths. The native assignment must consist of the call,
one target identifier reported as an error, the operator, and the value.
The recovered loop body must be a standalone assignment whose three fields
project to the original byte spans in both parser views. Record the spans on
the invocation and continue to render the original source tokens.

Extractor policy `local-for-v7` tries the left-shift shape after the
ordinary, indexed and assignment batch paths. The original tree must
place the call in the left field of the first link and report the
actual left operand as one identifier error. Follow only the left
children of a standalone `<<` chain. Compare the original left
operand, operator and right operand spans in both parser views.
Record the verified spans in source order without altering the
original comparison tokens.

Extractor policy `local-for-v8` adds a mixed-shape retry after all
single-shape batch paths. Resolve each original diagnostic against
the untouched tree and apply the relevant existing proof. Collapse
duplicate invocations only when their plans agree, and require at
least two fused shape types in the final disjoint batch. The original
cap, pragma guard, full-file and independent method checks still apply.
The mixed batch uses the same per-invocation provenance fields.

### C++ stream setup macros

`cpp_stream_macros.py` binds a bare identifier that the parser merged
with the next declaration. A uniquely bound local object-like macro
must supply complete stream setup calls and its own terminators. The
stream rule uses the same logical directive inventory as the loop rule.

The temporary semicolon separates the invocation and declaration in
the parser. Validate the split against the original field-aware
outline, preserve every previous method, and independently reparse the
exact new method slice. Project the original invocation and hide the
synthetic leaf before auditing the rendered atoms. The detached recovery
records the original binding along with `stream-statement-v1`. An active
stream profile uses representation version 12, including when both
options are enabled. The inactive flag is omitted from fingerprints and
report metadata.

### C++ labels before a conditional directive

C++ adapter 23 isolates one rejected `#ifdef` token owned by a label in a
compound statement. `cpp_conditional_label.py` binds the opening and the
original loose `#else` and `#endif` directives before releasing the failed
tree. The supported directive lines have no comments or continuations. The retry inserts a parser-only empty statement after the colon, so
the grammar can recover the directive group in the same compound statement.
A field-aware outline around the group must match the original, even if
the retry would otherwise produce a clean tree.

The returned tree hides the synthetic statement and maps coordinates back
to the original bytes. Rendering and classification see the original label
and all directive arms, with no added punctuation or selected configuration.
Remove the module and hook once an updated native grammar passes the exact
label, conditional-arm, scope and projection regressions directly.

### Line-spliced C++ function names

The isolated `cpp_spliced_name.py` adapter requires a complete function
definition with a plain, unqualified name. A native error must cover only
identifier fragments immediately preceding the native final name segment.
Each interior gap must be an original backslash-LF or backslash-CRLF. The
combined ASCII spelling must be an identifier outside the reserved keywords
and implementation-reserved double-underscore or underscore-uppercase names.
Require every original diagnostic to belong to a disjoint name plan.

The retry deletes only these interior splice bytes. The original-coordinate
projection accounts for both sides of each deletion and captures the complete
original name span. Acceptance requires a clean exact-byte retry, the joined
identifier in the original declarator field and unchanged surroundings.
Only method naming uses the logical spelling. Comparison atoms, hashes and
byte/LF spans use original source. Boundary continuations stay in the parser
view.

The generic deletion coordinate code also serves the existing Rust
whitespace adapter. Remove the C++ helper and its call site when the native
grammar passes the regression and fidelity tests. Adapter 21 identifies the
coverage change.
