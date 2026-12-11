# SemCloRe user manual

SemCloRe finds similar methods/functions or whole source files. You choose a text
representation, a primary comparator and a threshold. By default every eligible pair is
compared; optional candidate filters reduce the pairs reaching the primary; accepted pairs can receive additional secondary scores and appear in a
standalone HTML review page and a machine-readable JSON report.

SemCloRe is an independent implementation. The `nicad-lcs` comparator offers an
unmatched-line distance; it does not make extraction or normalization identical to
NiCad. Similarity results are evidence for review, not proof of functional equivalence.

## Contents

1. [Installation and first run](#installation-and-first-run)
2. [Choose the comparison units](#choose-the-comparison-units)
3. [Select files and languages](#select-files-and-languages)
4. [Normalize comparison text](#normalize-comparison-text)
5. [Choose comparators and thresholds](#choose-comparators-and-thresholds)
6. [Use an embedding server](#use-an-embedding-server)
7. [Offline mode](#offline-mode)
8. [Configure repeatable runs with TOML](#configure-repeatable-runs-with-toml)
9. [Review and process reports](#review-and-process-reports)
10. [Automate runs and troubleshoot](#automate-runs-and-troubleshoot)
11. [Performance and operating limits](#performance-and-operating-limits)
12. [Candidate filtering and index/query phases](#candidate-filtering-and-indexquery-phases)
13. [Command reference](#command-reference)

## Installation and first run

The [examples guide](examples.md) lists complete commands, prerequisites and
expected results for offline, between-project and provider-backed workflows.

Use Python 3.11 or newer. Install from the product directory into a local virtual
environment; Linuxbrew, Universal Ctags, a compiler and NiCad are not required.
Packaged Tree-sitter grammars provide extraction. Installation needs the selected
Python distributions to be available from your package index or local wheel store.
Runtime performs no automatic package installation or parser generation.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install '.[parsing,performance]'
.venv/bin/semclore --version
.venv/bin/semclore detect examples/file-demo --min-lines 1 --profile comments --primary levenshtein --threshold 0.8 --secondary token-jaccard --output demo-report
```

Open `demo-report/index.html` in a browser. `demo-report/results.json` contains the
same run and accepted pairs. The examples contain short methods, so this command
sets `--min-lines 1`; the ordinary minimum is five nonblank original lines.
Existing output directories require `--overwrite` or a different output name.

Activate the environment to use the shorter commands in the rest of this manual:

```sh
. .venv/bin/activate
semclore --help
semclore detect --help
```

On Windows, the corresponding executables are under `.venv\Scripts`; activation
uses the shell's activation script. `python -m semclore` is equivalent to the
installed console command. This manual's shell commands use POSIX syntax.

Installation options:

| Install | Provides |
| --- | --- |
| `pip install .` | Standard-library text kernels; raw/layout whole-file comparison |
| `pip install '.[parsing]'` | Method extraction and lexical transforms for supported languages |
| `pip install '.[performance]'` | RapidFuzz edit/`nicad-lcs` kernels and NumPy embedding cosine |
| `pip install '.[indexing,performance]'` | Chroma approximate candidate search and numeric kernels |
| `pip install '.[dev,parsing,performance]'` | Development checks, tests and build tooling as well |

Optional performance packages preserve the score definitions. Explicitly requesting
an unavailable backend is an error. Method extraction always needs its grammar;
Python's standard-library tokenizer alone does not provide method extraction here.

## Choose the comparison units

### Methods and functions

Method mode is the default. Full comparison text includes signature and body:

```sh
semclore detect ./project --primary token-jaccard --threshold 0.8 --profile comments --output methods-report
```

Use body-only text to compare implementations while excluding signatures:

```sh
semclore detect ./project --scope body --profile consistent --primary levenshtein --threshold 0.85 --output bodies-report
```

Body scope requires an explicit threshold. Original full methods and their
locations remain in reports. Size bounds apply to the full original method,
including nonblank comments, before normalization: defaults are 5–500 lines,
inclusive. `--min-lines` and `--max-lines` change these bounds.

Named nested definitions and recognized constructors are included by default.
Use `--no-include-nested` or `--no-include-constructors` to exclude them. Parent and
nested methods overlap, so those pairs are excluded unless `--include-overlapping`
is selected. Disjoint methods in one source file can be compared normally.
Anonymous lambdas/callbacks are excluded; named JavaScript/TypeScript arrow and
function bindings are included. Declarations without implementations are excluded.

### Whole files

`--file` makes each decoded file one unit and bypasses method splitting:

```sh
semclore detect ./project --file --profile raw --primary levenshtein --threshold 0.8 --output files-report
semclore detect ./documents --file --include '**/*.txt' --profile layout --primary line-lcs --threshold 0.8 --output text-report
```

Raw/layout whole-file comparison needs no parser. Comment, identifier or literal
transforms need a supported lexical adapter; syntax rendering also needs a parser.
Whole-file units ignore method line bounds and use the file-byte limit instead.
Body scope is not available for files.

### Streamed result bundles

Use `--format bundle --output run-v1` for large detection or extraction reports.
Bundle is an exclusive format with a fresh output directory; it cannot be mixed
with JSON/HTML, sent to stdout, or overwrite an earlier version. Ordinary JSON
and HTML output and their defaults remain unchanged.

```sh
semclore detect project --primary nicad-lcs --threshold 0 --pair-filter identity \
  --format bundle --output run-v1
```

`manifest.json` identifies `format=semclore-bundle`, bundle schema version 1,
record schema version 1, tool/Python versions, redacted effective settings,
comparators, extractors and final detection status. Its `shards` object lists
each kind's files, record counts, compressed and uncompressed byte counts and
SHA-256 of the compressed bytes. The summary file also has a SHA-256 entry.
`summary.json` contains the run metadata, aggregate statistics/coverage and record
counts, without copies of unit, pair, diagnostic or group records. Kinds without
records have empty shard lists.

Records use the existing JSON report fields. Units retain stable occurrence IDs,
paths/root/language, hashes, original UTF-8 byte and LF-based line spans, body and
comparison spans and parse status. Pairs retain both IDs, primary and requested
secondary scores and optional clone-type annotations. Diagnostics retain their
severity/reason, source path and parser node/location when available. Read/decode
errors have no invented syntax location. No occurrences or accepted pair records
are deduplicated. Pairs follow scoring order rather than a global in-memory sort.

Files are named `units-0001.jsonl.gz`, `pairs-0001.jsonl.gz`, and
`diagnostics-0001.jsonl.gz`, continuing with new numbered shards as needed.
Source/comparison text is excluded by default; `--include-source` opts in.
Groups default to `none`; explicit `--groups connected-components` adds `groups`
shards. A single large group or source record must fit the record bound.

Output shards and aggregate metadata files are strictly below 256 MiB, using a
conservative uncompressed rotation threshold below 128 MiB. An oversized single
record fails explicitly.
Pair/diagnostic spools rotate at 32 MiB of initial JSON payload; each SQLite spool
file is capped at 512 MiB even if annotations grow. These bounds leave room below
a 2 GiB per-file runner limit. All scratch spools live in the staged output tree.
The source corpus, comparator preparation, candidate/index state and optional
component graph remain resident: this is not constant-memory source analysis.
Decision-model validation currently requires JSON/HTML and is rejected early in
bundle mode. Secondary comparators and clone classification are supported.

Detection writes to a hidden sibling temporary directory with `INCOMPLETE.json`.
After all shards are closed/hashed and scratch spools removed, a prepared manifest
replaces that marker's contents. The staged directory is moved into place, then
the marker is atomically renamed to `manifest.json` as the commit operation.
Detection, write or publication failures retain explicit incomplete evidence;
an absent final manifest or remaining marker must never be interpreted as a
finished bundle. A final `partial` run is a finished report with source coverage
errors, not a failed publication. Earlier report versions are never replaced.

`semclore.bundle.BundleReader(directory)` checks schema, safe paths and hashes and
streams `records("units")`, `records("pairs")`, or `records("diagnostics")`.
Record counts, uncompressed sizes and gzip integrity are checked as each iterator
is exhausted. Consumers doing partial scans must not claim full validation.
Join pair endpoints to unit metadata by stable ID; do not merge occurrences by
source hash. For the Python API, `detect()` with bundle formats publishes the
bundle and returns its summary dictionary; normal formats still return the full
in-memory report for `write_report()`.

### Source analysis and method coverage

A successfully analysed source need not contain eligible methods. Top-level
scripts, header declarations and interfaces can produce no method units while
the scan remains `complete`. Informational diagnostics identify `no_methods`
(no extractable named methods) and `filtered` (all methods excluded by inclusion
or size settings). These are coverage outcomes, not syntax failures.

`statistics.source_outcomes` counts each discovered source in one category:
`with_units`, `no_methods`, `filtered`, `empty_comparison`, `parse_error`,
`representation_error`, `read_error`, or `size_excluded`. Parse errors take
precedence over method availability; `parse_error` sources may still contribute
unaffected units. Representation errors take precedence over usable units from
the same file. Read errors include decoding and NUL-byte rejection. Raw file
mode does not claim a clean parse when no parser is required; its successful
units count as `with_units`. Empty/blank comparison text is informational.

These counts sum to `files_discovered` in a published report and match between
serial and parallel extraction. Unsupported inferred languages are excluded
during discovery and retain their existing informational diagnostics; explicitly
unsupported method languages fail configuration. No-unit outcomes do not imply
the source has no clones. Error diagnostics still produce partial reports, and
strict parsing still aborts on syntax errors.

### Within one root or between two roots

One root defaults to `within` mode, comparing eligible unordered pairs once. Two
roots default to `between` mode, comparing only across the roots:

```sh
semclore detect ./before ./after --profile comments --primary levenshtein --threshold 0.85 --output changes-report
```

Roots may be directories or individual files. `--mode within` requires one root;
`--mode between` requires two. Identical physical files/slices are excluded even
when addressed through hard-linked aliases. Source symlinks are not followed.
Separate occurrences of identical text remain distinct units.

### Extract without comparison

Inspect discovery, extraction and comparison text before a large detection run:

```sh
semclore extract ./project --language python --min-lines 1 --profile comments --output extracted-report
semclore extract ./project --language java --output - > methods.json
```

Extraction does not require a threshold, load comparators, enumerate pairs or
contact an embedding provider. It uses the same source selection, normalization
and syntax-rendering options. The report has units and diagnostics but no clone pairs.

## Select files and languages

```sh
semclore languages
semclore detect ./project --language python --include '**/*.py' --exclude '**/generated/**' --primary token-jaccard --threshold 0.8 --output selected-report
```

`--language`, `--include` and `--exclude` can be repeated. Patterns match paths
relative to each root, using `/`; a leading `**/` also matches the root level.
Quote globs so the shell does not expand them. Exclusions win over inclusions.
Hidden paths and the directories `node_modules`, `vendor`, `build`, `dist` and
`__pycache__` are ignored. The selected output directory is excluded from discovery.
Unknown extensions are skipped in ordinary directory scans; an explicit file root
or include pattern can select arbitrary text in file mode.

| Language ID | Typical extensions | Method and lexical support |
| --- | --- | --- |
| `python` | `.py` | Functions, methods, async definitions, decorators, nested definitions |
| `java` | `.java` | Methods and constructors, including compact record constructors |
| `c` | `.c`, `.h` | Named function implementations |
| `cpp` | `.cpp`, `.cc`, `.cxx`, `.hpp`, `.hh`, `.hxx` | Functions, class methods, constructors/destructors, operators, templates |
| `javascript` | `.js`, `.jsx`, `.mjs`, `.cjs` | Named functions/methods and named arrow/function bindings |
| `typescript` | `.ts`, `.tsx` | Implementations and named bindings; TSX uses its separate grammar |
| `c_sharp` | `.cs` | Methods, constructors/destructors, operators, local functions, concrete accessors |
| `go` | `.go` | Functions and receiver methods |
| `rust` | `.rs` | Implemented function items in modules, impls and traits |

Rust here is an input language, not an implementation or installation toolchain.
Use `semclore languages` for the installed program's language IDs. `.h` defaults
to C. Force C++ when selecting C++ headers:

```sh
semclore extract ./include --include '**/*.h' --force-language cpp --output headers-report
```

`--force-language` applies to every selected file, so pair it with suitable
inclusion patterns. Lexical scopes and qualified names are syntactic, not resolved
symbols. C/C++ preprocessing, includes and builds are not executed. Declaration
macros and syntax that requires surrounding class/build context can prevent extraction.

Sources decode strictly with `--encoding utf-8` by default. The default
`--max-file-bytes` is 2,000,000; larger files are excluded with diagnostics, not
truncated. Read/decode/NUL/syntax failures can make a report partial. The default
`--parse-errors skip-affected` retains unaffected methods; `strict` stops on parse
errors. Whole-file lexical/syntax processing excludes uncertain files. Raw file
text can be compared without parsing, including incomplete code.

### Known upstream C++ and Java grammar limits

The C/C++ adapter accommodates a pinned-grammar defect affecting spaces/tabs at
the end of an otherwise complete include directive, such as `#include <stdio.h> `
followed by a newline. These lines can now parse cleanly, including with strict
error handling. A byte-aligned parser view preserves all original source text,
hashes and byte/LF report locations. No source file is trimmed or rewritten, and
unrelated syntax diagnostics remain. This does not expand macros, render templates
or supply missing build context. This was introduced in C/C++ adapter version 4.

Introduced in C++ adapter version 5, compatibility also covers recognised parenthesised comma expressions
in `for` initialisers, for example:

```cpp
int f() {
    int i = 1, j = 0;
    for ((i = i - 1, j = 0); i >= 0; (i--, j++)) {}
    return j;
}
```

Original parentheses, commas, literals, source hashes and byte/LF spans are retained
in reports and comparisons. Recovery requires otherwise clean syntax and separately
validated expression components. It excludes statement expressions/lambda components and assignment
targets requiring additional type context; uncertain cases keep their diagnostics.
It neither determines runtime behaviour nor supplies missing declarations or headers.
Starting with C++ adapter version 7, the same validation also covers parenthesised
return expressions and conditional-expression branches, including:

```cpp
int value(int a) { return (a = 1, 2); }
int choose(int a, bool flag) { return flag ? (a = 1, 2) : (a = 3, 4); }
```

The parser-only view retains every original comma and grouping delimiter in
rendered comparisons; it does not substitute binary-operator source text. Original
token roles, expression and enclosing-context bounds must match the independently
validated components. Invalid components, unrelated errors and unresolved nested
comma expressions retain their diagnostics. Variable initialisers and other
contexts remain outside this conservative workaround. Clean upstream parsers
bypass it entirely; the compatibility module and its parser call site can be
removed once replacement grammars pass these regression and negative controls.
Starting with C++ adapter version 8, it also covers `do`/`while` conditions and
parenthesised `for` updates:

```cpp
int controls(int a) {
    do {} while (a = 1, 0);
    for (; a < 3; (a = 3, ++a)) {}
    return a;
}
```

These contexts use the same independently validated components and exact
original-token checks. Loop parentheses, bodies and surrounding fields must
remain unchanged in the parser view. Other source errors still prevent this conservative
repair. This does not enable partial repair of mixed-error files.

Starting with C++ adapter version 9, complete parenthesised operands of binary
operators and pointer dereference/address-of operators are also covered:

```cpp
int right(int a) { return 1 + (a = 1, 2); }
int left(int a) { return (a = 1, 2) + 1; }
int dereference(int *p, int *q) { return *(p = q, p); }
int **address(int *p, int *q) { return &(p = q, p); }
```

The original parentheses isolate each operand from surrounding precedence. The
enclosing operator, operand fields, sibling roles and bounds must remain unchanged,
as well as every independently validated original token. Direct call arguments,
variable initialisers and other unary operators remain outside this workaround;
invalid components, opaque recovery and unrelated errors retain their diagnostics.

Starting with C++ adapter version 13, the same validation also covers a narrow
paired-error recovery in a complete parenthesised return or expression statement:

```cpp
int combine(int, int);
void observe(int);
int value(int a, int b) {
    return (a = combine(b, b), b = a, observe(b), a);
}
```

The pinned grammar can insert a missing `)` at the first outer comma and then
reject the original final `)`. Recovery requires balanced original parentheses,
complete native token coverage and independently valid components. Comments,
strings, raw strings and nested call/subscript delimiters cannot supply outer
separators. Both original grouping delimiters and every original comma remain in
rendering, normalization and classification. The surrounding statement bounds,
fields and punctuation must survive a clean full-file retry.

This paired-error path excludes template arguments, unresolved nested comma
failures and unrelated errors. It does not supply missing original parentheses,
expand macros or establish C++ type correctness. Existing native-clean parses
still bypass compatibility.

The paired-error path also supports a parenthesised **alternative** in a returned
conditional expression, including a chain of alternatives with clean conditions
and other branches. For example:

```cpp
int f(int x, int y) {
    return x ? y : (x = f(x, y), y = f(x, y), x);
}
```

The pinned grammar can insert a close at the first outer comma and reject the
original final close. Recovery preserves the conditional fields, original return
boundary, prefix token roles and complete original group. Each component must
parse independently, and the full retry must be clean. This does not infer missing
source parentheses or repair arbitrary conditional branches. Crossed delimiters,
erroneous conditions/other branches and unrelated errors retain diagnostics.
C++ extraction adapter 14 records this extension; representation formats and
thresholds are unchanged.

Some sized-return friend headers already parse without errors, for example:

```cpp
struct V {
    unsigned long friend value(V a) { return 1; }
};
```

The pinned C++ grammar can incorrectly label `friend` as a type name in this
header. C++ extraction adapter 15 preserves it as a keyword during identifier
normalization, syntax rendering and clone classification. The same correction
applies to a complete friend function declaration with this sized-return shape
when analysing a whole file. Ordinary type names, comments and literal contents
remain unchanged, and C identifiers named `friend` keep their identifier role.

An extracted friend definition needs its verified original class context for
syntax rendering, including when the isolated fragment appears to parse cleanly.
The detector supplies this context; direct rendering callers must supply the
exact original source and byte span through `source_context`. No class wrapper
or intended declaration is inferred. Original source hashes, byte/line spans and
diagnostics remain authoritative. Corrected roles can change identifier-normalized
comparison text or clone labels; pin adapter 15 when comparing with prior results.

Starting with C++ adapter version 18, compatibility also covers a functional
`void` conversion used directly in a return or expression statement, with one
explicitly parenthesised comma operand:

```cpp
void finish(int a, int b) { return void((a = 0, b = 1)); }
void observe(int a, int b) { void((a = 0, b = 1)); }
```

The `void` keyword, both pairs of parentheses, original commas, comments and
source locations remain intact. The retry must preserve the conversion's argument
field and its enclosing return/expression statement as well as independently
validated operand tokens and roles. This does not enable ordinary function-call
arguments, other functional type conversions, multiple arguments, unresolved
nested comma errors or conversions in other enclosing contexts. Unsupported or
malformed cases retain their original diagnostics; syntax acceptance does not
establish C++ type validity.

This comma-expression repair does not apply to C and does not validate C++ types
or expand macros. Existing locked studies keep their pinned adapter identities.

### Non-leading C++ friend definitions

C++ permits a friend specifier after the return type. The pinned grammar can
reject a complete definition such as:

```cpp
struct V {
    int x;
    V friend operator+(V a, V b) { return {a.x + b.x}; }
};
```

SemCloRe narrowly retries diagnosed `friend` tokens in definitions inside
non-local classes, structs and unions. The original keyword, source bytes,
hashes, method/body spans and LF line locations remain authoritative, including
under identifier/literal normalization and clone classification. No keyword is
moved or deleted in the comparison text. Syntax rendering of an extracted friend
uses its verified original class context and emits only the selected definition;
class scaffolding is never added to the comparison.

A retry must parse the whole source cleanly with identical surrounding syntax,
lexical roles and function/class bounds. Unrelated failures and unsupported
recovery remain diagnosed. Global/local friend definitions, duplicate specifiers
and declaration-only errors are outside this repair. Already clean parses,
including leading-friend spellings, are unchanged. Syntax acceptance does not
establish C++ binding or type correctness. C++ adapter version 12 identifies this
coverage change.

### C++ pointer-array allocation compatibility

The pinned grammar can reject an uninitialised pointer-array allocation such as
`int** f(int n){return new int*[n];}`. SemCloRe recognises a narrow recovery shape
and retries a parser-only view. The same shape can occur in an assignment or a
declaration initializer. Multiple plain pointer stars and qualified/template type
names are supported when the original grammar exposes complete boundaries.

Original `*` tokens, source text, hashes, byte/line spans, lexical roles and both
normalisation and classification input remain authoritative. The retry must parse
cleanly, preserve the type prefix and surrounding syntax, and form the expected
array allocation. Unrelated errors retain the original diagnostics. Placement
new, pointer qualifiers, comment-separated stars and
other fragmented recovery remain outside this repair. Already clean parses are
unchanged.
Syntax acceptance does not establish type correctness or valid array bounds.
C++ adapter version 11 identifies this coverage change.

C++ adapter 17 additionally handles a complete pointer-array tail that native
recovery folds together with a following identifier-led expression statement:

```cpp
void f(int n) {
    auto p = new int*[n];
    p = p;
}
```

This extension requires a complete one-name array bound, two original semicolons
and an ordinary compound-statement scope. Multiple pointer levels and qualified
or template type prefixes are supported. Both statements are independently parsed
in an isolated validation batch before a clean full retry. Only original pointer
stars are masked in the allocation's parser view; the following statement is
validated verbatim. Their original tokens, field roles, spans and surrounding
scope must agree. No delimiters, types or names are guessed. Complex fragmented
bounds, unbraced controlled-statement splitting and unrelated errors remain
unsupported. This does not validate C++ types or bindings. C extraction is unchanged.

C++ adapter 19 also handles certain brace-initialised pointer arrays, for example
`new int*[n]{nullptr}` and `new int*[n]{new int(1)}`. The pinned grammar can
misread the array bound and braces as a lambda capture and body, then report a
syntax error inside it. Recovery requires a complete one-name bound and original
braces. The retry must recognise the exact initializer list and preserve its
tokens, roles and surrounding syntax. Clean parses such as `new int*[n]{}`
bypass the retry. Complex bounds, unrelated errors and unsupported shapes retain
their diagnostics.

### Declarations directly after a C++ if condition

C++ adapter 20 handles a diagnosed single primitive variable declaration used
directly as the consequence of an unbraced `if`, for example:

```cpp
void f(int x) {
    if (x) int local = 0;
    else ++x;
}
```

The parser checks the complete declaration and uses temporary braces around it.
The comparison tokens and source spans come from the original file. The retry
must preserve the surrounding syntax, including which `if` owns an `else`.
Alternative branches, multiple declarators and unsupported forms retain
their original diagnostics. Clean parses use the native tree.

C++ adapter 22 extends this recovery to the unbraced body of a classic
`for` loop. For example, `for (int i = 0; i < n; ++i) int local = i;`
can retain its enclosing method. The retry preserves the original header
fields and semicolons and exposes the declaration directly as the loop
body. Range-based loops and other control bodies stay outside this
extension.

### Opt-in C++ local for macros

For source-spelling comparisons of methods that use simple local loop macros,
enable `--cpp-local-for-macros`. Use C++-only input, a full method, syntax
rendering, comment stripping and the exact comparator with an explicit
threshold.

```sh
.venv/bin/semclore detect project --force-language cpp --method --render syntax \
  --strip-comments --cpp-local-for-macros --primary exact --threshold 1 --output clones
```

For example, the parser can recover a method containing `EACH(i, n)`
immediately before its loop body when the same file defines
`#define EACH(i, n) for (int i = 0; i < (n); ++i)` above the call.
The definition must be unique, unconditional and before the invocation.
One direct function-like macro can repair a sole matching diagnostic.
The comparison uses the original `EACH ( i , n )` spelling and the original
body. Two differently spelled calls stay distinct even when their expansions
agree. Equal method text can still have different definitions. Recovery
records include the definition hash and byte span, original invocation span
and the preprocessing policy.

The same option handles one level of forwarding to a direct local loop macro.

```cpp
#define LOOP(index, start, stop) for (int index = (start); index < (stop); ++index)
#define EACH(index, count) LOOP(index, 0, count)

void visit(int);
void visit_all(int count) {
    EACH(i, count)
        visit(i);
}
```

Both bindings must be unique, unconditional and established before the
original invocation. Forwarded arguments can use the outer formals, numbers
and supported punctuation. The method compares the original `EACH ( i , count )`
tokens. A recovered unit records the outer definition in `definition_span`
and `definition_sha256`, plus the target in `forwarded_definition_span` and
`forwarded_definition_sha256`. Chains, variadic dispatch and redefined or
undefined targets retain the original diagnostic.

The loop option can recover several independently bound invocations in one
file with up to 12 original diagnostics. The earliest diagnostic must bind
to a loop macro. The full parser view must be clean, and each new method
must pass its own original-span and token checks before any diagnostics
are cleared. A method recovered in a batch reports policy `batch-local-for-v1`.
Its `invocations` list records the original bindings for the calls in that
method, including any forwarded or alias definition. Single-invocation
recoveries retain their original provenance fields.

A batch can also recover a loop call followed by an indexed expression
such as `EACH(i, n) values[i] = 0;`. In this case the grammar can attach
the array receiver to the macro call as an error. SemCloRe verifies the
separate call, receiver and index list in the original source. It checks
that the recovered loop body begins at the receiver and contains the same
index span. For these invocations, `indexed_operand_spans` records the
original `receiver` and `indices` byte ranges.

The same option handles a local loop call followed by a standalone assignment,
such as `EACH(i, n) total += i;`, when the grammar treats the call as the
assignment target. Both parser views must recover an assignment with the
original target, operator and value. The invocation records their byte ranges
in `assignment_operand_spans` as `target`, `operator` and `value`.

A batch can recover a loop body such as `EACH(i, n) out << i << 7;`
when the grammar has attached the call to a standalone left-shift
expression. Both parser views must recover the same original left
operand and every link in the chain. The invocation records their
byte ranges in `shift_operand_spans` as `target` and ordered
`links`, each with an `operator` and `value` span.

A file can also recover a mixture of these shapes, for example
`EACH(i, n) values[i] = i;` followed by `EACH(j, n) total += j;`.
This retry requires independent binding evidence for every original
diagnostic and at least two distinct fused shapes. The existing
12-diagnostic limit and source checks also apply. Each invocation
retains its own original spans and binding metadata.

The option also supports one object-like type alias used directly in the loop
macro's replacement text.

```cpp
#define Index long long
#define EACH(i, n) for (Index i = 0; i < (n); ++i)

void visit(long long);
void visit_all(long long count) {
    EACH(i, count)
        visit(i);
}
```

Use an ordinary macro name and the replacement `long long` or `long long int`.
The alias and loop macro must have unique, unconditional definitions before the
call. Use a single-line alias definition without comments. The parser uses the
type spelling to recover the loop. The comparison
retains the original `EACH ( i , count )`. In a recovered unit,
`type_alias_definition_span` and `type_alias_definition_sha256` identify the
original alias alongside the existing loop definition fields. Keyword macros
such as `#define int long long`, aliases in invocation arguments and aliases
used through forwarding remain outside this rule.

The policy leaves conditional arms in the original source and selects no
configuration. Unsupported calls and bindings that depend on external includes
retain their diagnostic. Use a full method, the default brace style and no line
filter. Literal rewriting, blind renaming and clone-type classification are
unavailable.

#### Consistent renaming with direct local loop macros

Combine `--cpp-local-for-macros` with `--normalize-identifiers consistent`
to compare methods with consistently renamed identifiers:

```sh
.venv/bin/semclore detect project --force-language cpp --method --render syntax \
  --strip-comments --cpp-local-for-macros --normalize-identifiers consistent \
  --primary exact --threshold 1 --output clones
```

This profile recovers direct local loop calls, including a batch within the
12-diagnostic limit when each original diagnostic binds independently to a
supported call. For example, two files can use the same definition
`#define EACH(i, start, end) for (int i = (start); i < (end); ++i)`
with calls `EACH(i, 0, count)` and `EACH(pos, 0, limit)`. SemCloRe verifies
that each identifier argument occupies a plain identifier role in every
substitution. It uses the same lexical numbering for those arguments and
the surrounding method, shared across all calls in that method. Each argument
must be used by the header. Supported arguments are a plain identifier, a
digits-only integer token, or an identifier with a single integer offset such
as `count - 1` or `limit + 1`. Every substituted copy of an offset must remain
one complete binary expression. For example, a replacement that substitutes
`count + 1` directly before `* 2` can change the grouping and is rejected.
A batch can also recover a call that the native grammar fused with an indexed
loop body, such as `EACH(i, count) values[i] = i;`. Both parser views must
place the original receiver and indices in the recovered body before their
identifiers can be renamed. A separate retry handles an assignment body such
as `EACH(i, count) total += i;`. It checks the original target, operator and
value spans in both views. A separate left-shift retry preserves the receiver
and every operator and value in an expression such as
`EACH(i, count) out << i << 7;`. Definition-owned identifiers, forwarding,
aliases and mixed fused batches are outside this profile. If any call or
diagnostic in a batch cannot be proved, the entire source retains its native
diagnostics and methods.
Leave `--cpp-stream-macros` disabled.

Comparison retains each macro name and includes the original definition SHA-256
for each call in source order. Different definitions, including differences
in definition whitespace, therefore produce different comparison text.
Original source spans, source hashes and invocation provenance are preserved.
Recovered units report policy `consistent-direct-local-for-v1` for a
single-call source recovery or `consistent-batch-local-for-v1` for a batch
source recovery. A batch unit's `invocations` list records only the calls
belonging to that method, including when it contains one call.
Comparisons are lexical and do not establish that the code behaves identically.

### Opt-in C++ stream setup macros

Use `--cpp-stream-macros` to recover a method containing a bare local
macro that supplies its own statement terminator.

```cpp
#include <iostream>
#define SETUP std::ios_base::sync_with_stdio(false); std::cin.tie(nullptr);

int example() {
    SETUP
    int value = 0;
    return value;
}
```

```sh
.venv/bin/semclore detect project --force-language cpp --method --render syntax \
  --strip-comments --cpp-stream-macros --primary exact --threshold 1 --output clones
```

The rule requires one matching diagnostic and a unique, unconditional,
single-line object-like definition before the invocation. Supported
replacements are complete stream setup calls to `sync_with_stdio` or
`tie`, with a supported stream receiver and a fixed argument such as
`false`, `0` or `nullptr`. The bare name starts its line or follows the
opening brace directly. The next line starts the declaration that the
parser originally attached to the macro name. Intervening binding directives
and potential pragma operators retain the original diagnostic.

The comparison retains the original name and declaration tokens. In the
example the renderer emits `SETUP int value = 0 ;`, omitting the
parser-only semicolon. Recovered units record `stream-statement-v1` and
the original invocation span, definition span and definition SHA-256
under `cpp_macro_recovery`. The option can be used with
`--cpp-local-for-macros`. Unsupported bindings retain their diagnostics.
Use full-method exact syntax comparisons with comment stripping and the
default brace style. Body-only comparison, token rewriting, line filters
and clone classification are unavailable with this option.

### C++ labels before a conditional directive

C++ adapter 23 can retain a method when an ordinary label immediately
precedes a flat `#ifdef` group and the parser rejects the opening
directive. For example, both settings of `TRACE` leave a valid destination
for the jump in this source.

```cpp
void trace(int);

void f(int n) {
again:
#ifdef TRACE
    trace(n);
#endif
    if (--n > 0) goto again;
}
```

The method keeps the label, all conditional directives and all branch
tokens at their original spans. No macro configuration is selected.
The recovery requires a plain identifier in the `#ifdef` header, an explicit
`#endif`, a following statement and a sole matching diagnostic. An optional `#else` is supported.
Nested conditionals, `#elif` and changes outside the group retain
the original diagnostics.

### C++ function names continued across lines

C++ adapter 21 handles a diagnosed unqualified function-definition name split
by a backslash immediately followed by LF or CRLF. For example:

```cpp
int ma\
in() { return 0; }
```

The method name is reported as `main` and its byte and line spans still select
the original text. Comparison input retains the physical spelling of the name
as one identifier atom. Identifier abstraction applies to that whole atom.
The retry requires a complete return type, parameters and body. Spaces or
comments between fragments, reserved keywords and implementation-reserved
double-underscore or underscore-uppercase names, other token contexts and
unrelated errors retain their diagnostics.

### Empty function-like macro compatibility

C adapter version 7 and C++ adapter version 16 extend the removable workaround
for trailing spaces/tabs after an empty function-like macro. The native grammar
can absorb the next physical line as replacement text: a directive, declaration
or even an entire function. This can produce errors or a clean parse with missing
methods. For example, the space after `)` in these bytes is significant:

```python
b"#define EMPTY(x) \nint f(void){return 1;}\n"
```

SemCloRe extracts `f` from this input. Adjacent definitions are also supported:

```python
b"#define FIRST() \n#define SECOND() \t\nint f(void){return 1;}\n"
```

The adapter changes only the trailing horizontal gap in an internal byte-aligned
parser view, leaving the original LF in place. It does not expand macros or choose
conditional arms. Original source text, literal/comment contents, hashes and
byte/LF report spans remain authoritative. Earlier adapters C6/C++10 covered only
swallowed unadorned `#endif` directives.

Recovery requires a clean full retry, unchanged macro names/parameters, all
previously visible conditional headers/arm markers, and recognised opaque atoms.
Adjacent hidden definitions are discovered in batches, with all changes accepted
or rolled back together. The retry reuses existing language compatibility stages.
Real backslash continuations, multiline parameter headers, nonempty/object-like
replacements, incomplete headers, opaque recovery and unrelated source errors
remain outside this repair.
A candidate that would become part of a newly exposed literal is rejected. This
is conservative grammar compatibility, not general preprocessing or proof of
compiler validity. A corrected upstream parse with properly terminated empty
macros bypasses retries.

### C# conditional constructor initialisers

C# adapter version 3 accepts complete conditional constructor initialisers,
including:

```csharp
class C {
    C()
#if LOCAL_TEST
        : this(1)
#else
        : this(2)
#endif
    { }
    C(int value) { }
}
```

The constructor remains one source occurrence with its full original span, including
both arms and the directives. Both arms are syntax-checked and retained in source
comparisons and classification; no build configuration is selected. Original calls,
literals, comments, hashes and byte/LF locations remain authoritative. This does
not establish type correctness, resolve project dependencies or expand preprocessing.
Recovery requires flat, complete `#if`/optional `#elif`/`#else`/`#endif` groups with
one complete `:this(...)` or `:base(...)` initializer per arm. Nested groups, partial
initializers and unusually complex statement/callable contexts retain their
original diagnostics. Unrelated syntax errors also remain errors.

### Java underscore identifiers

The pinned grammar rejects some `_` method names that a Java 8 source profile
accepts. Request narrow identifier compatibility explicitly:

```sh
semclore detect java-project --language java --java-underscore-identifiers \
  --render syntax --primary exact --threshold 1 --output java-compatibility
```

```toml
[representation]
java_underscore_identifiers = true
```

The default is false; `--no-java-underscore-identifiers` overrides a TOML request.
It supports Java source and syntax rendering, requires an explicit detection
threshold and cannot combine with Python/Rust source policies. Active raw file
mode requires parsing; default raw file mode remains parser-free.

This covers exposed single-character underscore identifiers, preserving original
method/type/variable names, calls, comments, literals, source hashes and byte/LF
spans. Declaration and reference roles are consistent during identifier
normalization. Larger names and numeric separators are untouched. Escaped spellings
and modern unnamed-pattern/lambda-parameter contexts are outside this narrow
compatibility; unsupported cases retain their original parse/diagnostics. An
unrelated remaining error restores the original parse, preserving strict/partial
run handling. The parser-only identifier never becomes comparison text or tokens.

Successful compatibility does not establish Java 8 provenance, validate every
source-version rule or prove compilation/type correctness. Later Java source
profiles reject ordinary underscore identifiers; original version metadata remains
unresolved unless independently documented. Neither labels nor study admission
are inferred from acceptance.

Reports retain the Boolean choice in effective settings, extractor metadata and
per-unit `java_underscore_identifiers`/`representation` fields. Active mode uses
representation version 10 and a separate fingerprint. Disabled modes preserve
historical record shapes, fingerprints and numeric threshold defaults.

### Rust try-macro compatibility

The pinned grammar rejects some `try!` macro calls accepted by a Rust2015 compiler.
Use an explicit compatibility request when those calls belong in the analysis:

```sh
semclore detect rust-project --language rust --rust-try-macro \
  --primary exact --threshold 1 --output rust-compatibility
```

```toml
[representation]
rust_try_macro = true
```

The default is false; `--no-rust-try-macro` overrides a TOML request. It supports
Rust with source rendering and requires an explicit detection threshold. It cannot
be combined with Python source policies. With it enabled, raw whole-file mode also
requires parsing. An unrelated remaining syntax error restores the original parse
and its diagnostics; strict and partial-run handling remain unchanged.

This is a narrow syntax compatibility option. Successful parsing does not establish
Rust2015 provenance, validate every edition-specific rule or prove compilation/type
correctness. Newer editions reject ordinary `try!` uses; a published source's original
edition remains unresolved unless independently documented. The option covers macro
call names, including qualified calls, rather than general `try` identifiers/blocks.
Comments, strings and opaque macro token trees are untouched. Comment-separated
macro-name/bang gaps are outside this compatibility path.

Source bytes, `try` spelling, hashes and original byte/LF spans are preserved. The
parser-only identifier never enters comparison text or classifier tokens. It
composes with the default Rust macro-whitespace adapter. Reports record the choice
in effective settings, extractor metadata and each unit's `rust_try_macro` and
`representation` fields. Active compatibility uses representation version 9 and a
separate fingerprint; disabled modes retain their historical record shapes and
fingerprints. No Rust edition label is inferred or added. Existing numeric
thresholds and declared study populations are unchanged.

### Rust macro whitespace

Rust adapter version 3 accepts diagnosed ASCII whitespace gaps in macro
syntax, including:

```rust
macro_rules ! id { ($ x:expr) => { $ x }; }
fn value() -> i32 { id!(1) }
```

The grammar compatibility view retains original source bytes, literals, comments,
hashes and reported byte/LF spans. It does not expand macros or determine runtime
behaviour. Only the parser's view compacts these gaps; mapped node bounds always
refer to the original snapshot. Original whitespace within a macro atom remains
in comparison/classification source slices. Unrelated errors retain their original
diagnostics. Unicode metavariable names and comment-separated gaps are outside
this conservative workaround. No edition is inferred or changed: legacy `try!`
remains outside this fix even when a Rust2015 compiler accepts it. Reports record
Rust adapter version 3; other language adapters are unaffected.

C/C++ ordinary strings continued with backslash followed by CRLF receive a
narrow grammar compatibility retry. For example, these are physical source lines
(the backslash is followed immediately by CRLF):

```c
const char *message = "first\
second";
```

Original literal contents, source bytes, hashes and byte/LF spans remain exact.
The parser-only view is independently checked against the original spliced
literal and must produce a clean complete source with matching literal bounds.
This includes prefixed ordinary strings and multiple continuations; it does not
normalise source line endings or expand macros. Raw strings, character literals
and preprocessor token bodies are outside this repair. Unrelated source errors
retain diagnostics. Clean parser results are unchanged, including cases where a
compiler might reject syntax accepted by the grammar: this is not full compiler
validation. Reports record C adapter5 / C++ adapter6; no switch is required.

The pinned `tree-sitter-cpp==0.23.4` and `tree-sitter-java==0.23.5` grammars
can reject valid source. For example, the C++ grammar rejects scalar pointer
allocation such as `new int*`, and pointer arrays such as:

```cpp
int** f(int n) { return new int*[n]; }
```

This is tracked in [upstream C++ issue #289](https://github.com/tree-sitter/tree-sitter-cpp/issues/289).
The Java grammar rejects a parenthesised assignment target, including:

```java
class Example { int f(int x) { return (x) |= 1; } }
```

Simple assignment such as `(x) = 1` and other compound assignment operators
are also affected, as are parenthesised field and array-element targets.
Parenthesised variables remain variables in Java; see
[JLS 15.8.5](https://docs.oracle.com/javase/specs/jls/se17/html/jls-15.html#jls-15.8.5).
These examples also fail with upstream grammar source checked on 15 November
2026, so updating to the latest published packages does not resolve them.

SemCloRe retains the syntax diagnostics and excludes error-overlapping methods
under the default `--parse-errors skip-affected`; independently unaffected methods
can still be extracted. The report remains partial. `strict` stops the run; it does not
change the grammar. Treat excluded methods as missing coverage. Parser-free raw
file comparison is available with `--file --profile raw`, but compares whole files
and does not recover method extraction. Its file-unit population cannot replace
method-level coverage or overlap counts. SemCloRe does not remove parentheses,
rewrite allocations or suppress these errors to make the source appear valid.

## Normalize comparison text

Profiles set several independent flags. Explicit flags override the selected
profile; no source file is edited.

| Profile | Layout | Strip comments | Identifiers | Abstract literals |
| --- | --- | --- | --- | --- |
| `raw` | No | No | Keep | No |
| `layout` | Yes | No | Keep | No |
| `comments` | Yes | Yes | Keep | No |
| `blind` | Yes | Yes | All to `ID` | Yes |
| `consistent` | Yes | Yes | Per-unit `ID1`, `ID2`, … | Yes |

Layout standardizes line endings, trailing horizontal spaces, blank lines and
common indentation. With layout disabled, text outside explicit lexical edits
retains its original spacing and line endings. Comment removal protects strings
and Python docstrings. Literal abstraction uses typed `STR`, `NUM`, `BOOL` and
`NONE` placeholders; it is independent of identifier renaming.

Use `--layout`, `--strip-comments`, `--normalize-identifiers none|blind|consistent`
and `--normalize-literals` independently. Boolean flags have `--no-...` forms:

```sh
semclore detect ./project --profile blind --no-normalize-literals --primary token-jaccard --threshold 0.8 --output names-report
```

Identifier mapping resets for each method or whole-file unit. It does not resolve
bindings, inheritance or overloads. The same spelling can occur in unrelated scopes;
comparison text is not intended to compile.

### Literal-preserving layout

Layout preserves retained Python literal contents by default. Use `--layout` or a
layout-enabled profile to normalize layout outside literals:

```sh
semclore detect ./project --language python --profile comments \
  --primary exact --threshold 1 --output literal-preserving-report
```

`--layout-literals preserve` explicitly selects the default; TOML uses
`layout_literals = "preserve"` in `[representation]`. With layout enabled and
literals retained, this source representation has normalization version 6 and
requires an explicit detection threshold. It obtains literal boundaries from the
selected Python lexical adapter, shields multiline atoms during layout and restores
exact CR/LF sequences, blank rows, trailing spaces and indentation. Interpolated
strings are opaque complete atoms, including their expressions. Source snapshots,
hashes, unit IDs and reported byte/line spans remain original; comparison hashes
may change.

For example, these multiline strings differ by an internal blank line. Default
layout preserves that difference:

```python
a = """first
second"""

b = """first

second"""
```

Indentation inside a literal is also part of its contents, so these strings remain
different even when the surrounding code is dedented:

```python
a = """first
    second"""

b = """first
second"""
```

Trailing spaces and line endings matter too. Python's `repr()` notation makes
these differences visible; the following lines represent distinct string values:

```text
'first\nsecond'
'first  \nsecond'  # Two spaces before the newline.
'first\r\nsecond'  # CRLF instead of LF.
```

Multiline formatted strings receive the same protection. This entire atom,
including its interpolation expressions, is retained exactly:

```python
message = f"""Hello {name},

    Your result is {result}.
"""
```

The `normalize` policy can erase the blank-line and whitespace differences shown
above. Explicit literal abstraction instead replaces literals with placeholders,
as described below.

**Compatibility change:** earlier versions normalized layout inside literals by
default. Select `--layout-literals normalize` (TOML: `layout_literals = "normalize"`)
to reproduce that behaviour, including its historical comparison fingerprints and
threshold-catalogue eligibility. It can trim whitespace or remove blank lines
inside multiline literals. The provisional name `legacy` is no longer accepted.
Old frozen study snapshots remain unchanged; new studies must record and pin the
chosen representation. Historical thresholds are not transferred to preservation.

Explicit literal abstraction, including `blind`/`consistent`, still replaces
literals before layout, so this setting has no effect when literals are abstracted.
It also has no effect with layout disabled, including raw mode; these representations
retain their historical identities and threshold rules.

Preservation currently supports Python source rendering only. Layout with retained
literals in other languages requires an explicit `normalize` policy until their
adapters can guarantee complete literal boundaries. Syntax rendering with layout
and retained literals likewise requires `normalize`. This setting does not
canonicalize internal token spacing, identify the source's original Python version,
or reproduce NiCad's representation. JSON, HTML and bundle provenance record the
selected policy when layout is enabled.

### Canonical Python whitespace

`--python-whitespace canonical` normalizes Python token spacing and relative block
indentation. The default, `source`, retains the existing representation and cache
identity. Select a layout-enabled profile (or `--layout`) and an explicit threshold:

```sh
semclore detect ./project --language python --profile comments \
  --python-whitespace canonical --primary exact --threshold 1 --output canonical-report
```

These formatting variants produce the same comparison text:

```text
# First source:
def f(x):
    return x+1  # explanation

# Second source:
def f ( x ) :
  return x + 1
```

With comment removal enabled by `comments`, both become:

```text
def f ( x ) :
    return x + 1
```

The representation uses one ASCII space between tokens, four spaces per relative
block depth and LF logical line endings. Blank lines and physical continuation
wrapping disappear outside literals. A method's original enclosing indentation
is removed, but its relative INDENT/DEDENT structure remains: moving a statement
into or out of an `if`, loop or other suite still changes comparison text. Token
order, spelling and boundaries remain distinct; this is not an AST equivalence
or a NiCad representation. Semicolon-separated statements and separate logical
lines remain distinct.

Retained strings, including single-line and multiline interpolated/template strings,
remain complete opaque atoms with exact original contents and line endings.
Thus `"a  b"` differs from `"a b"`, and literal blank lines remain significant.
The mode requires `layout_literals = "preserve"` when literals are retained;
explicit literal abstraction still takes precedence and may use either literal
layout policy. Identifier abstraction and call preservation remain independent.

Comments are removed only when `strip_comments` is enabled. Otherwise their exact
text and order are retained, and each comment ends its output line. A retained
comment inside a continued expression can therefore preserve a line break.

TOML uses `python_whitespace = "canonical"` in `[representation]`. The representation
has normalization version 7 and distinct provenance/fingerprints in JSON, HTML and
bundles. It supports Python 2.7 and host Python 3 through the selected dialect
adapter; an unset dialect uses the host tokenizer. It requires Python source
rendering and rejects other languages and syntax rendering. Source snapshots,
occurrence IDs, source hashes, reported byte/line spans and coverage rules remain
unchanged. Historical calibrated thresholds are not transferred to this mode;
existing settings, catalogue entries and frozen study snapshots remain unchanged.

### Python source dialects

`--python-dialect python2` selects Python 2.7 source syntax;
`--python-dialect python3` selects the running interpreter's Python 3 syntax.
SemCloRe itself continues to run on Python 3.11 or later. Install `.[parsing]` for
these modes; no Python 2 interpreter is required. For example:

```sh
semclore detect ./python2-project --python-dialect python2 --profile comments \
  --primary exact --threshold 1 --format bundle --output python2-report-v1
```

TOML uses `python_dialect = "python2"` or `"python3"` in `[representation]`.
The CLI value overrides TOML. When unset, existing extraction, normalization,
report configuration and cache identities remain unchanged. There is no dialect
guessing or fallback in these explicit modes. Partition mixed-version Python inputs
using their dataset/project metadata and run each declared dialect separately.

Python 2 uses pinned `parso==0.7.1`, the last Parso release with its 2.7 grammar.
It handles print/exec statements, old exception syntax, tuple parameters, long and
octal literals, Python 2 indentation and `from __future__ import print_function`.
The Python 2 not-equal spelling `<>` is supported alongside `!=`, including in
canonical whitespace mode. For example, `return left<>right` becomes
`return left <> right`; the operator is not changed to `!=`. A local tokenizer
compatibility adapter recognises adjacent `<>` without rewriting original source,
strings or comments. Whitespace-separated `< >` remains invalid syntax, and
Python 3 validation is unchanged.
A mapped indentation view supplies Python 2's eight-column tab stops to Parso
without editing whitespace inside multiline literals.
Tree-sitter uses an additional byte-aligned indentation view with those same tab
stops, so equivalent mixed-tab/space prefixes retain the correct block structure.
Literal interiors, original source, reported spans and comparison text are preserved.
Identifier and call roles come from that grammar, including names such as `async`
that Python 3 reserves. Its source caches are disabled and alternate Parso versions are rejected explicitly.
Tree-sitter extracts
method boundaries from a byte-aligned syntax view; original source bytes, hashes,
names, byte spans and line coordinates are retained. Strings and comments are
never rewritten to select the dialect. Python 3 uses the host AST for source
validation and the existing tokenizer/AST normalization helpers; its available
minor-version syntax is recorded in extractor metadata.

Python 2 `exec` statements support compound operands such as string formatting
and repetition, calls, attributes, subscriptions and namespace arguments. Only
CST-identified keywords are adapted for Tree-sitter; original source and lexical
roles supply normalization and clone classification. Analysed code is never executed.

Python extraction supports LF, CRLF and bare-CR source newlines. The shared
Tree-sitter view maps bare CR to LF without adding/removing bytes and keeps CRLF
pairs intact, including escaped string continuations. Original source, hashes,
byte spans and LF-based report line coordinates are preserved. Method and body
normalization derive indentation context from logical CR/LF boundaries. Python
Tree-sitter adapter version 3 identifies this extraction fix; normalization and
threshold catalogue identities are unchanged.

The selected dialect validates the full source before method or file extraction.
With the default `--parse-errors skip-affected`, a dialect syntax error remains a source
failure and makes the report partial. Methods can still be retained when their
complete top-level declaration or compound statement independently validates in
the selected dialect and their boundaries do not overlap syntax diagnostics.
Recovery preserves valid leading future-import context and original indentation;
it does not repair source or try the other dialect. An invalid enclosing class or
compound statement excludes all its methods, even apparently valid siblings.
Malformed or misplaced module future imports prevent recovery when their context
is uncertain.
Invalid sources produce no whole-file units; `--parse-errors strict` aborts as usual.
Recovered units have `parse_status = "recovered-file"`; they do not increase the
count of successfully parsed source files. Syntax validation does not establish
runtime compatibility. Method/body normalization uses validated Python 2 roles,
so future imports retain their effect after slicing. Python 2 treats Python 3 soft
keyword spellings as ordinary identifiers, independently of the Python 3
`python_soft_keywords` setting.

Explicit dialects use representation version 5 and require an explicit detection
threshold. Existing calibrated cutoffs are not transferred. Reports, bundles and
index/cache provenance retain the dialect, parser/grammar identity and effective
representation fingerprint. Python 2 adapter version 8 identifies compound-operator
support in parsing and canonical layout. It includes the tab-stop fix from version 7,
the exec fix from version 6 and recovery from version 5;
Python 3 adapter version 3 includes UTF-8 file-signature handling as well as
dialect recovery. A leading UTF-8 BOM is accepted as a file signature; a second
BOM, an interior BOM outside a literal/comment, or a conflicting encoding cookie
remains invalid. Diagnostics, extracted spans and hashes refer to the original
source bytes, including the signature. Syntax validation never executes source.

Python 3 and unset-dialect lexical comparison consume the initial signature before
tokenization. BOM characters inside literals remain literal contents. Raw comparison
retains the signature. Python 2 comparison is unchanged. The host-tokenizer
fingerprint includes this signature policy, and explicit Python 3 and fallback
identities include the revised adapter. Raw unset-dialect identities and threshold
defaults remain unchanged. No existing research snapshot is changed.

### Python soft keywords

Python's `match`, `case`, `_`, and (on Python 3.12+) `type` can be ordinary
identifiers or grammatical keywords. The default `--python-soft-keywords legacy`
retains the historical behavior of preserving these spellings everywhere. Opt in
to `--python-soft-keywords syntax` to rename ordinary identifiers while preserving
match/case statements, wildcard patterns and type-alias keywords. For example,
`def f(match): return match` and `def g(value): return value` become identical under
blind normalization in syntax mode. Strings and comments retain their usual policies.

Syntax mode uses the running Python interpreter's parser and reports invalid or
unsupported syntax as a representation diagnostic. When renaming identifiers it
has representation version 4 and requires an explicit threshold; historical
calibrated cutoffs are not transferred to it. Legacy mode retains its fingerprints
and packaged defaults. Research snapshots remain unchanged. See
[the runnable configuration](../examples/python-soft-keywords.toml), whose command
accepts a source directory and prints JSON. Two such one-line functions produce
one accepted pair with its explicit exact-match threshold.

### Preserve call-site names

`--preserve-calls none|capitalized|all` controls names exempt from blind/consistent
renaming. The default is `none`. `capitalized` preserves recognized callee names
starting with ASCII A–Z; `all` preserves every recognized callee name. Receivers,
arguments and declaration names still normalize. Preserved names do not consume
consistent-identifier sequence numbers. The policy has no effect if identifiers
are kept unchanged. Complex computed/function-pointer calls and constructors have
language-specific syntactic limits; this is not binding-aware call analysis.

```sh
semclore detect ./project --profile blind --preserve-calls capitalized --primary nicad-lcs --threshold 0.30 --output calls-report
```

### Python dialect fallback

`--python-dialect python3-then-python2` is an opt-in compatibility policy for Python
sources with uncertain dialects. It requires `.[parsing]`, Python source rendering
and an explicit detection threshold.

```sh
semclore detect ./mixed-python --language python --python-dialect python3-then-python2 \
  --profile comments --primary exact --threshold 1 --format bundle --output fallback-v1
```

TOML uses `python_dialect = "python3-then-python2"` in `[representation]`. The CLI
value takes precedence. The existing unset and explicit `python2`/`python3` modes
retain their behaviour and identities.

The policy validates the whole source with host Python 3 first. Only a `SyntaxError`
at that boundary triggers a Python 2.7 syntax attempt. For example, a source with
`print 1` can select Python 2; a source containing `print(1)` that Python 3 accepts
stays in Python 3. A clean parse with no methods, filtered methods or empty
comparison text also stays in Python 3. Read/decode, resource, parser-backend,
extraction and normalization failures remain errors and never trigger another
profile. Both configured parser backends must be installed before starting a run.
This selects an analysis profile; it does not infer the source's original Python
version or prove runtime compatibility.

Each source is analysed and normalized with one concrete profile. Successful
Python 2 fallback does not make a run partial merely because Python 3 rejected it.
If both syntax attempts reject the source, it remains a source failure. Recover
mode uses Python 3 alone to recover independently valid enclosing statements,
following the explicit Python 3 recovery rules above. It never unions units from
two dialects. Recovered methods keep `parse_status = "recovered-file"`; whole-file
units remain unavailable. Strict mode aborts and bundle output remains incomplete.

JSON, HTML and bundle diagnostics include one informational
`node_type = "python_dialect_selection"` record per source reaching the syntax
boundary, including sources with no methods. Its `python_dialect_selection` object
records the policy/version, ordered actual attempts, their `accepted`, `rejected`
or `error` status and rejection diagnostics or backend error, plus
`selected_dialect` and `analysis_dialect`. Unattempted profiles have no attempt
record. When both reject, `selected_dialect` is null and `analysis_dialect` is
`python3`. This informational record includes original source hashes and a full
source byte span. Read/decode and size exclusions occur before selection.

Each resulting unit records `python_dialect` for the profile used and a concrete
`representation` mapping with its settings, scope, version and fingerprint. Source
snapshots, occurrence IDs and original byte/line spans remain unchanged. A recovered
unit's profile describes its recovery view, not whole-source acceptance.
Run-level representation version 8 identifies the selection policy and includes
both concrete representation fingerprints and parser identities. Selected views
retain their native normalization versions (for example, 7 with canonical spacing).
The extractor catalogue lists Python 3 as `python` and Python 2 as `python:python2`.

Comparators can compare occurrences selected under different profiles; the unit
metadata allows those pairs to be partitioned afterwards. Every occurrence and
accepted pair is retained under the existing eligibility rules. For studies with
published version labels, continue using declared-dialect runs and immutable source
or package pins. Historical calibrated thresholds are not transferred to this mode.

### Experimental syntax rendering

`--render source` is the default. `--render syntax` constructs deterministic
comparison lines for C, C++ and Java. It requires full scope and an explicit
threshold for detection. It can also operate on whole files.

```sh
semclore detect ./project --language java --render syntax --profile blind --preserve-calls capitalized --primary nicad-lcs --brace-style separate --line-filter closing-braces --threshold 0.30 --output syntax-report
semclore extract ./project --language java --render syntax --line-filter closing-braces --output syntax-units
```

`--brace-style separate` is the default; `attached-control` attaches opening braces
to control headers. `--line-filter closing-braces` removes blank and standalone
closing-brace comparison lines after rendering; `none` is the default. It retains
other syntax such as `};`, directives and protected literal text. Nondefault brace
style and line filtering require syntax rendering. Original locations and method
size bounds never refer to the rendered line sequence.

Java constructors, including compact record constructors, retain their original
signature and body. The renderer supplies enclosing-type context when needed for
parsing, excludes that context from comparison text and lexical normalisation,
and preserves original source locations. This is recorded as renderer version
`syntax-lines-v3`; source rendering is unchanged.

C/C++ directives remain opaque logical lines with every conditional branch; macros
are not expanded. Actual syntax errors remain exclusions. Unsupported inferred
languages in directory scans are skipped with diagnostics; explicit unsupported
requests are errors. Rendering is not NiCad compatibility. Its cutoff must be chosen
for this representation; do not assume a source-line cutoff transfers unchanged.

## Choose comparators and thresholds

Select one `--primary` and zero or more repeated `--secondary` comparators:

```sh
semclore measures
semclore detect ./project --profile comments --primary levenshtein --threshold 0.8 --secondary token-jaccard --secondary nicad-lcs --output scored-report
```

A similarity accepts `score >= threshold`; a distance accepts `score <= threshold`,
including equality. Only the primary decides which pairs are reported. Every
selected secondary scores every accepted pair; it has no decision threshold and
cannot add/remove pairs. With no accepted pairs, secondaries are not prepared and
an embedding secondary never contacts its server. Primary and secondary IDs must
be distinct. Secondary errors fail the run, rather than omit a requested score.

| Comparator ID | Meaning | Native direction/range |
| --- | --- | --- |
| `exact` | Equality of comparison strings | Similarity 0 or 1 |
| `edit-distance` | Unit-cost Unicode-character Levenshtein distance | Distance ≥ 0 |
| `levenshtein` | 1 − edit distance / maximum character count | Similarity [0, 1] |
| `line-lcs` | Twice exact-line LCS / sum of line counts | Similarity [0, 1] |
| `nicad-lcs` | (Maximum line count − exact-line LCS) / maximum line count | Distance [0, 1] |
| `token-jaccard` | Set Jaccard of Unicode word runs and punctuation tokens | Similarity [0, 1] |
| `char-ngram-dice` | Set Dice of character n-grams; default n=3 | Similarity [0, 1] |
| `tfidf-cosine` | Corpus-fitted, normalized lexical TF-IDF | Similarity [0, 1] |
| `ollama-cosine` | Cosine between prepared source embeddings | Similarity [−1, 1] |

Both LCS comparators match whole lines exactly, retaining order and repeats.
For `a\nb` versus `a\nb\nc`, `line-lcs` is 0.8 while `nicad-lcs` is 1/3.
These thresholds are not interchangeable. Set/token measures do not preserve order.

TF-IDF fits `idf(t)=log((1+N)/(1+df(t)))+1` with raw token counts and L2
normalization. Duplicate occurrences count as documents, and a TF-IDF secondary
fits the full eligible corpus rather than just matching participants. Adding files
can therefore change an unchanged pair's TF-IDF score. No case folding, stop-word
removal or external training corpus is implicit. A zero-vector cosine is an error.

`levenshtein`, `edit-distance` and `nicad-lcs` accept a `backend` option of `auto`,
`python` or `rapidfuzz`. Embedding cosine accepts `cosine_backend` of `auto`,
`python` or `numpy`. `char-ngram-dice` accepts positive integer `n`. Backend choice
and versions appear in the report. See [comparator development](comparators.md)
for implementing and installing your own comparator.

### Default and explicit thresholds

An omitted threshold uses the packaged default matching the effective comparator,
normalization, call policy and model. `--target structural` is the default;
`--target functional` selects functional/shared-functionality similarity. Neither
means equivalence. The target chooses a cutoff; it does not change the comparator.

Defaults cover full source representations matching raw, comments with
`--layout-literals normalize`, blind or consistent effective profiles for
`line-lcs`, `nicad-lcs`, `levenshtein`,
`token-jaccard`, `char-ngram-dice` (n=3), `tfidf-cosine`, and the supported pinned
embedding models. Layout-only, body scope, syntax rendering, custom settings,
`exact`, `edit-distance`, retained-literal preservation and other models require an
explicit threshold.

```sh
semclore detect ./project --primary token-jaccard --profile comments \
  --layout-literals normalize --target structural --output default-cutoff-report
```

Defaults are starting points, not universal accuracy guarantees. For your intended
clone relation, choose a representative set of reviewed pairs, select the threshold
on development data and check it separately on held-out data. Changing scope,
representation, model, dimensions, context options or comparator can require a new
threshold. An explicit `--threshold` always overrides the catalog.

Packaged embedding defaults currently recognize these exact model names, with
matching pinned model digests:

- `benjaminj/octen-embedding-8b:latest`
- `embeddinggemma-2:740m`
- `jina-code-embeddings:1.5b-last`
- `qwen3-embedding:8b-q4_K_M`

Other installed embedding models work with an explicit threshold. A matching name
alone does not establish matching weights or tokenizer behavior.

For a model-calibrated default, SemCloRe verifies the model digest rather than
trusting a mutable tag. A mismatch fails the run. Use the matching model, or choose
and validate an explicit threshold for the actual installed model; do not relabel
an unrelated model merely to reuse a cutoff.

## Use an embedding server

SemCloRe sends comparison texts to an explicitly selected embedding model through
Ollama's `/api/embed` endpoint, then computes cosines locally. It does not pull,
install or select a chat model automatically. A service implementing the required
Ollama endpoints may be local, remote or exposed through an existing tunnel;
SemCloRe does not establish SSH connections.

The default Ollama URL is `http://localhost:11434`. Supply the server's reachable
base URL if it listens elsewhere. List names before selecting an installed model:

```sh
semclore models --ollama-url http://localhost:11434
semclore detect ./project --primary ollama-cosine --profile comments --threshold 0.85 --ollama-url http://localhost:11434 --ollama-model MODEL_NAME --output embedding-report
```

Replace `MODEL_NAME` with an exact installed embedding model name from the listing.
Threshold 0.85 illustrates explicit configuration; choose it for your actual model
and representation. To embed only pairs accepted by a textual primary:

```sh
semclore detect ./project --primary token-jaccard --threshold 0.8 --secondary ollama-cosine --ollama-model MODEL_NAME --output secondary-embedding-report
```

### Ollama configuration

Set provider options in `[measures.ollama-cosine]`:

| Key | Default / purpose |
| --- | --- |
| `base_url` | `http://localhost:11434`; HTTP(S), no embedded URL credentials/query/fragment |
| `model` | Required installed embedding model name |
| `expected_model_digest` | Optional exact model pin; default lookup supplies its supported pin |
| `batch_size` | 32 distinct texts, also subject to request-byte limits |
| `concurrency` | 1; maximum 32 parallel requests |
| `timeout_seconds` | 600 seconds per HTTP attempt |
| `max_retries` | 2; at most 10, for transient transport/429/5xx failures |
| `max_request_bytes` | 1,000,000 serialized UTF-8 bytes |
| `max_response_bytes` | 32,000,000 response bytes |
| `truncate` | Must be false |
| `options` | `{num_ctx = 16384}`; finite JSON-compatible provider options |
| `dimensions` | Optional positive requested vector dimension |
| `keep_alive` | Optional provider keep-alive string |
| `cosine_backend` | `auto`, `python` or `numpy` |
| `cache_directory` | `.semclore-cache`; empty string disables persistent caching |
| `cache_identity` | User-assigned cache identity; overrides discovered digest unless a digest is pinned |
| `api_key_env` | Optional environment variable containing a bearer secret |
| `api_key` | Optional bearer secret; prefer `api_key_env` |

Inputs are deduplicated by comparison text while unit occurrences remain distinct.
Count and serialized-byte bounds both apply to batches. One oversized snippet,
context rejection, missing/invalid vector or failed secondary aborts detection.
There is no implicit truncation, chunking or omission of rejected inputs. Retries
have bounded backoff, and HTTP redirects are refused. Reduce selection, adjust
model/context settings, or choose another explicit model when an input is rejected.

### Using separate Ollama instances

By default, embeddings and decision validation both use
`http://localhost:11434`, so one Ollama service can provide both endpoints. Use
separate instances when the roles need different machines, hardware, capacity,
scaling, maintenance schedules or operational ownership. For example, a GPU server can handle
decision models while a separate host handles embedding requests.

Set the embedding and validation URLs independently. The endpoints below are
illustrative; replace the hostnames with addresses reachable from the machine
running SemCloRe:

```sh
semclore detect ./project \
  --primary ollama-cosine --threshold 0.85 \
  --ollama-model EMBEDDING_MODEL \
  --ollama-url http://embedding-host:11434 \
  --validate-pairs --decision-model DECISION_MODEL \
  --validation-ollama-url http://decision-host:11434 \
  --output separate-provider-report
```

The same settings can be recorded in TOML:

```toml
schema_version = 1

[input]
roots = ["./project"]

[comparison]
primary = "ollama-cosine"
threshold = 0.85

[measures.ollama-cosine]
model = "EMBEDDING_MODEL"
base_url = "http://embedding-host:11434"

[validation]
enabled = true
models = ["DECISION_MODEL"]
base_url = "http://decision-host:11434"
```

Keep one instance if a single service has enough memory and throughput; it is
simpler and avoids duplicating server processes. Separate endpoints do not by
themselves guarantee faster inference: two instances on one GPU may compete for
memory and compute, and keeping both models resident can increase memory use.
On one host, the services also need distinct listening ports; on separate hosts,
each can use its own local default port.
Choose concurrency and model residency based on the capacity of each server.
Both endpoints receive source text, so apply the same data-handling requirements
to each. See [embedding configuration](#use-an-embedding-server) and
[decision-model setup](decision-models.md).


### OpenRouter embedding models

Select the distinct `openrouter-cosine` comparator for hosted embeddings. It uses
OpenRouter's embeddings endpoint and computes cosine scores locally. It requires an
explicit `--threshold`; Ollama calibration entries do not apply. Configure a model
and API key in TOML, for example:

```toml
[comparison]
primary = "openrouter-cosine"
threshold = 0.8 # Example only; choose and evaluate a threshold for your use.

[measures.openrouter-cosine]
model = "qwen/qwen3-embedding-8b"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
cache_identity = "my-qwen-route-v1"
```

Export `OPENROUTER_API_KEY` before running SemCloRe. An optional
`cache_identity` enables persistent vector caching; it is a user assertion, not
a remote weight pin. Change it if you change the model revision or upstream route
and want a fresh cache namespace. Without a model digest or explicit cache identity,
persistent caching is disabled. Offline mode requires the explicit identity and a
complete cache, and sends no provider request. The report records the selected
model, provider, reported input-token usage and provider-reported cost when supplied;
the remote weights/upstream route are not verified by SemCloRe.

OpenRouter receives the selected source text and requires a reachable HTTPS API,
an API key and any required account credits. Check its live
[embedding model catalogue](https://openrouter.ai/collections/embedding-models/)
and [API documentation](https://openrouter.ai/docs/api/api-reference/embeddings/create-embeddings)
for currently available model IDs, routes and prices. Model descriptions and prices
do not establish clone-detection quality. Compare candidate vectors on your intended
source before choosing a model or threshold. `openrouter-cosine` is currently a
primary/secondary comparator; the `--pair-filter embedding` candidate index remains
Ollama-backed.

### Cache and source data

```sh
semclore cache inspect
semclore cache clear
semclore cache inspect --directory ./my-vector-cache
```

The SQLite database stores vectors and opaque hashed keys, not plaintext source.
Identity includes comparison text, endpoint, model digest/explicit identity,
representation, plugin version, dimensions and provider options. Missing immutable
identity disables persistent reuse unless `cache_identity` is explicitly supplied.
In online mode, when discovery returns a model digest, preparation rechecks it
after all vectors are validated, including cache-only runs. A changed/missing digest
or failed final check aborts preparation. Newly fetched vectors are cached only after verification;
older cache keys are deliberately not reused after this identity-check change.
These boundary checks cannot detect a transient tag change that is reverted between
checks. Embed-only proxies retain the explicit-identity/no-cache behavior above.
Damaged entries are discarded and recomputed; an unsupported schema fails explicitly.
Clearing removes vector rows without deleting unrelated files.

### Offline mode

Use `--offline` (or `[execution] offline = true`) to make detection fail closed
without SemCloRe-managed remote service access. Embedding preparation reads the cache in read-only
mode and makes no `/api/tags` or `/api/embed` requests. Every requested vector must
already exist and pass checksum, dimension and numeric validation; a missing or
damaged vector aborts the run before report publication. A cache miss is never
filled from a provider. The selected model needs `expected_model_digest` matching
the identity used to populate the cache, or an explicit `cache_identity` set both
when populating and consuming it. An explicit identity becomes the cache key unless
an expected digest is also set; it does not verify model weights. A digest is part
of the key when pinned. The digest is a cache-key assertion in offline runs, not a
live check of installed weights; reports
mark that distinction. An explicit cache identity is the user's assertion of model
identity.

Offline mode rejects OpenRouter validation. Ollama decision validation is allowed
only on `localhost` or a loopback IP address. Local file access, comparison and
Chroma index construction remain available. Third-party comparator or candidate
plugins execute trusted Python code and are not sandboxed by this option. The
offline flag is included in run configuration and embedding statistics.

```sh
semclore detect ./project --primary ollama-cosine --threshold 0.85 \
  --ollama-model MODEL_NAME --ollama-model-digest EXPECTED_DIGEST \
  --offline --output offline-report
```

This requires a complete cache prepared with the same model identity, endpoint,
representation and vector options. Use this mode when the embedding server is
unavailable or when the run must not send requests to it.

Reports normally contain original and comparison source. `--no-include-source`
omits both from JSON and HTML, while retaining paths, locations, hashes and scores.
In online mode it does not prevent an embedding comparator from sending comparison
texts to its configured endpoint. Configuration secrets are redacted from public report settings.

Request recording (`--validation-record-requests` or `validation.record_requests`)
includes source inside the provider request. It cannot be combined with source
omission: configuration fails before contacting a provider, even if validation is
disabled. Remove request recording or explicitly enable source inclusion.

## Configure repeatable runs with TOML

No parent-directory config is discovered automatically. Select a file explicitly:

```sh
semclore detect --config examples/semclore.toml
```

Precedence is explicit command-line value, TOML value, built-in default. A repeated
CLI list replaces the configured list instead of extending it. Boolean false values
are real overrides. TOML paths are relative to the TOML directory; CLI paths are
relative to the current working directory. Unknown tables/keys are errors.

A complete example (adjust roots/output for its location):

```toml
schema_version = 1

[input]
roots = ["./project"]
languages = ["python"]
exclude = ["**/generated/**"]
max_file_bytes = 2000000

[extraction]
min_lines = 5
max_lines = 500
include_nested = true
include_constructors = true
parse_errors = "skip-affected"

[representation]
profile = "comments"
scope = "full"
rendering = "source"
brace_style = "separate"
line_filter = "none"
preserve_calls = "none"

[comparison]
unit = "method"
mode = "within"
primary = "levenshtein"
secondary = ["token-jaccard"]
threshold = 0.8
cross_language = false
include_overlapping = false

[report]
directory = "./results"
formats = ["json", "html"]
include_source = true
overwrite = false
groups = "connected-components"
```

All supported table keys:

| Table | Keys |
| --- | --- |
| `execution` | `offline`, `extraction_workers`, `workers` |
| `input` | `roots`, `languages`, `include`, `exclude`, `encoding`, `max_file_bytes`, `force_language` |
| `extraction` | `min_lines`, `max_lines`, `include_nested`, `include_constructors`, `parse_errors` |
| `representation` | `profile`, `layout`, `layout_literals`, `python_whitespace`, `strip_comments`, `identifiers`, `literals`, `scope`, `preserve_calls`, `python_soft_keywords`, `rendering`, `brace_style`, `line_filter` |
| `comparison` | `unit`, `mode`, `primary` (or `measure` alias), `secondary`, `threshold`, `target`, `cross_language`, `include_overlapping` |
| `report` | `directory`, `formats`, `include_source`, `overwrite`, `groups` |
| `measures.ID` | That selected comparator's options; see the comparator/provider sections |

CLI uses hyphenated names such as `--min-lines`; TOML uses underscores. Identifier
and literal flags are `--normalize-identifiers` and `--normalize-literals`, while
TOML uses `identifiers` and `literals`. An embedding example is included at
[`examples/embeddings.toml`](../examples/embeddings.toml).

## Review and process reports

Default directory output contains `results.json` and `index.html`. HTML is a
standalone offline file with path/language/score filters, source comparison views,
accepted pair navigation and optional groups. Presentation filters do not rerun
scoring. Long source lines scroll within each source pane; wide accepted-pair tables
scroll horizontally within the report. Source/path content is inserted as text, not executable HTML. No remote
assets or telemetry are loaded by the report.

Use repeated `--format json`/`--format html` to choose formats, or JSON stdout:

```sh
semclore detect ./project --primary levenshtein --threshold 0.8 --format json --output ./json-report
semclore detect ./project --primary levenshtein --threshold 0.8 --output - > clones.json
semclore detect ./project --primary levenshtein --threshold 0.8 --no-include-source --output redacted-report
```

The HTML header shows the recorded identifier, literal, comment, layout and scope
settings beside the threshold. When identifiers are normalized, it also shows call
preservation and, for Python units, the soft-keyword policy. These are effective
settings, including overrides, rather than a profile name. Syntax-rendering reports
also show brace style and line filtering.

Do not send HTML format to stdout. Existing output requires `--overwrite`; only
selected report files are replaced and unrelated files are retained. Payloads are
rendered first and each file is atomically replaced. JSON and HTML replacements
are not a single multi-file filesystem transaction.

### JSON schema overview

Schema version 1 contains:

| Field | Content |
| --- | --- |
| `run` | Operation, tool/Python versions, creation time, complete/partial status, effective settings, comparator and parser metadata |
| `units` | Stable occurrence IDs, root-relative paths, original positions, names, hashes, and source/comparison text when included |
| `pairs` | Accepted edges with `left`/`right` unit IDs, `primary_score`, and every requested `secondary_scores` entry |
| `groups` | Connected components of accepted edges, if requested |
| `diagnostics` | Exclusions, input errors and reasons with available source coordinates |
| `statistics` | Discovered files, units, exclusions, comparisons, matches, comparator activity and elapsed phases |

Only accepted pairs are serialized, so the report is not a full distance matrix.
Look up each pair's endpoints in `units` by ID. Scores retain native direction and
range; a value of zero is a real measurement. A group is connected accepted edges,
not an assertion that every two members pass the threshold: similarity is not transitive.

Byte ranges are zero-based, half-open offsets in the decoded source re-encoded as
UTF-8, even if input `--encoding` is different. Lines are one-based inclusive;
columns are zero-based UTF-8 byte columns, and the exclusive endpoint can lie at
column zero on the following line. `original_bytes_hash` covers the original file
bytes; `source_hash` covers the original unit slice encoded as UTF-8. Normalized
text can differ in length and line count without changing original locations.
Timestamps/timings vary; stable unit IDs depend on the same root identity/path,
language, span and source contents, not only the normalized text.

### Optional clone-type labels

`--classify-clones` annotates accepted pairs as `T1`, `T2`, `T3S`, `T3M` or `T3W`.
It uses original full methods/files, independently of detection normalization.
Remaining Type-3 pairs use normalized token LCS similarity: strong ≥70%, medium
≥50%, weak <50%. T1/T2 equality takes precedence. JSON includes `clone_type` and
`classification_similarity`; HTML adds a type column. The option is off by default.
See [the classification guide](clone-classification.md) for literal/identifier
rules, source scope, dependencies, timing and the limits of these annotations.
TOML: `[comparison] classify_clones = true`; disable with `--no-classify-clones`.

### Optional decision-model validation

Use `--validate-pairs` to attach native decision-model judgments to accepted pairs:

```sh
semclore detect ./project --primary nicad-lcs --threshold 0.3 --validate-pairs --decision-model d3:9b-q8_0 --validation-ollama-url http://localhost:11434 --output validated-report
```

The default Ollama decision URL is `http://localhost:11434`. Set
`--validation-ollama-url` or `[validation].base_url` when your server uses another
address. Embedding and decision requests may use the same Ollama service.
`--validation-prompt review.txt` selects UTF-8 review instructions. Original full
methods/files are sent by default; `--validation-source comparison` selects the
comparison text instead. Models return `clone`, `not_clone` or `uncertain`, with
probabilities. Rejected/uncertain pairs remain in the report; primary acceptance
and structural clone-type labels are preserved. These are model judgments, not
independent ground truth. See [pair validation](pair-validation.md) for model
installation, optional remote access, full TOML settings, probability/consensus rule, data
flow, budgets and timings. SemCloRe never automatically pulls models.

## Automate runs and troubleshoot

```sh
semclore detect ./project --primary token-jaccard --threshold 0.9 --fail-on-clones --output ci-clones
```

| Exit code | Meaning |
| --- | --- |
| 0 | Complete success, including no accepted pairs |
| 1 | Execution, provider, comparator or output failure |
| 2 | Invalid command, configuration or dependency selection |
| 3 | Partial scan: inspect errors and coverage before trusting absence of matches |
| 4 | Complete scan found matches and `--fail-on-clones` was selected |
| 130 | Keyboard interruption |

Partial status takes precedence over code 4. Info-level configured exclusions do
not by themselves make a run partial. Comparator/provider failures prevent a new
report from being published; a complete empty result is different from an error.

| Symptom | Action |
| --- | --- |
| No methods found | Check extensions/language, `--min-lines`, grammar installation and extraction diagnostics with `extract` |
| Missing grammar | Install `.[parsing]` in the same interpreter/environment running SemCloRe |
| Macro-heavy C/C++ loses methods | Inspect original syntax diagnostics; preprocessing is not performed; use file mode or narrower selection where appropriate |
| Output directory exists | Choose a new path or explicitly use `--overwrite` |
| No default for settings | Supply `--threshold`; body/syntax/custom settings are not automatically calibrated |
| Model digest mismatch | Use the matching model, or validate an explicit threshold for the actual model |
| Cannot reach embedding server | Check the configured endpoint and `models --ollama-url`; standard local Ollama uses port 11434; no model is pulled automatically |
| Embedding request rejected | Inspect model/context/input size; adjust selection or explicit provider options; source is never silently truncated |
| Secondary failed | Fix that comparator/provider or remove its selection; an omitted secondary score is not reported as success |
| Slow large run | Reduce selected units, choose a suitable kernel/backend, and inspect phase timings |

## Performance and operating limits

One root with N eligible units has at most N(N−1)/2 pairs; two roots have at most
N×M pairs. Language, overlap and physical-self exclusions reduce that count. There
are optional size and embedding candidate filters, including approximate search. Candidate
iteration is streamed, but source snapshots, prepared representations, vectors and
accepted pairs occupy memory. Large character-edit/line-LCS comparisons can remain
expensive even with a small number of files.

Filter inputs early, inspect extraction first, use accelerated kernels when useful,
and reuse model-qualified vector caches. Embedding as a secondary can avoid remote
preparation entirely when the primary accepts no pairs; otherwise only participating
units are needed for a corpus-independent embedding comparator. A TF-IDF secondary
still uses the full eligible corpus. Source code is never executed by the detector.

## Parallel source extraction

Use `--extraction-workers N` with `detect` or `extract` to parallelise file reading,
parsing, rendering and normalisation. The default is `1` (in-process). TOML uses
`[execution] extraction_workers = N`; an explicit CLI value takes precedence.
Primary scoring has the independent `--workers N` control. Global candidate indexing
and pair annotation remain serial. The extraction pool closes before scoring starts,
so the two worker counts apply to sequential phases and do not multiply.

```sh
semclore detect ./sources --primary nicad-lcs --threshold 0 --profile comments \
  --layout-literals normalize --render syntax --pair-filter identity \
  --extraction-workers 4 --output clones
```

Syntax rendering supports C, C++ and Java. For other supported method languages,
omit `--render syntax`. The identity filter groups equal comparison-line sequences
and preserves all eligible zero-distance NiCad-LCS matches; it requires that
comparator and threshold zero. It does not change source selection or normalisation.

Workers reuse language parsers and process batches of at most 16 files, targeting
1 MiB of input per batch. At most two batches per worker are outstanding. Large
files occupy their own batch and still obey `--max-file-bytes`. Results merge in
discovery order, retaining IDs, locations, diagnostics and classification inputs.
A worker failure stops the run. Provider configuration is never sent to workers.

More workers can cost more time on small inputs or slow storage. Measure repeated
1/2/4/8-worker runs before choosing a count. Reports expose
`statistics.extraction_execution`: requested/used workers, batch queue high-water
mark and aggregate batch CPU seconds. Worker CPU excludes startup and IPC;
`statistics.timings` CPU clocks cover the parent process only. The extraction wall
clock includes the pool lifetime. Classification preparation in workers has its own
CPU counter; the ordinary classification-preparation timer remains parent-only.
Embedding and decision-provider concurrency are separate settings.

When calling `detect()` from Python with multiple extraction workers, use an
importable script and an `if __name__ == "__main__":` guard, as required by spawn.

## Candidate filtering and index/query phases

The second root is indexed and the first root queries it; a single root queries
its own index. The default exhaustive strategy retains the previous behavior.
Use proven bounds for compatible primary comparators:

```sh
semclore detect ./A ./B --primary nicad-lcs --threshold 0.3 --pair-filter bounds --output bounded
```

Size windows (`--pair-filter size`) and exact/Chroma embedding retrieval
(`--pair-filter embedding`) are also available. Heuristic filters can discard
pairs that the primary would accept. The [filtering guide](candidate-filtering.md)
explains all options, guarantees, TOML, candidate plugins and performance clocks.
The [architecture guide](indexing-and-query.md) describes in-process index reuse
and the future persistence boundary. No saved source-index CLI exists yet.

Reports expose `statistics.candidates` and `statistics.timings`, including wall
and local CPU times for index construction, query and primary scoring. Nested
clocks overlap; do not add them. Remote server CPU and final report publication
are excluded from the total detection clock.

## Command reference

`semclore --version` prints the package version. `measures` (alias `comparators`)
lists built-in and installed entry-point IDs. `languages` lists source capabilities;
it does not assert optional grammar packages are installed. `models` accepts
`--ollama-url` and `--timeout`. `cache inspect|clear` accepts `--directory`.

`detect` and `extract` share the options below. For exact installed-version usage,
run `semclore detect --help` or `semclore extract --help`.

| Option(s) | Values / purpose |
| --- | --- |
| `-h`, `--help` | show this help message and exit |
| `--config` | explicit TOML configuration |
| `--workers` | CPU primary scoring processes; default 1; see [CPU parallelism](#cpu-parallelism) |
| `--offline`, `--no-offline` | Require cache-only embeddings and loopback-only decision validation; default off |
| `--file` | compare entire files |
| `--method` | compare methods/functions (default) |
| `--scope` | method comparison text: signature/body or body only Choices: `full`, `body`. |
| `--min-lines` | minimum nonblank method lines (5) |
| `--max-lines` | maximum nonblank method lines (500) |
| `--include-nested`, `--no-include-nested` | See the relevant manual section. |
| `--include-constructors`, `--no-include-constructors` | See the relevant manual section. |
| `--include-overlapping`, `--no-include-overlapping` | See the relevant manual section. |
| `--parse-errors` | See the relevant manual section. Choices: `skip-affected`, `strict`. |
| `--mode` | See the relevant manual section. Choices: `within`, `between`. |
| `--primary`, `--primary-comparator`, `--measure` | decision comparator (default: line-lcs) |
| `--secondary`, `--secondary-comparator` | score accepted pairs; repeat for multiple IDs |
| `--threshold` | inclusive primary threshold; overrides calibrated default |
| `--target` | calibration target (default: structural); functional includes shared functionality Choices: `structural`, `functional`. |
| `--ollama-url` | explicit Ollama endpoint base URL |
| `--ollama-model` | explicit, already installed embedding model |
| `--embedding-cache` | local embedding cache directory |
| `--ollama-model-digest` | expected digest used for cache identity and online pin checking |
| `--ollama-cache-identity` | explicit cache identity when no digest pin is used |
| `--validate-pairs`, `--no-validate-pairs` | Native decision-model annotations (default off) |
| `--decision-model` | Installed System One model; repeat for consensus (default d3:9b-q8_0) |
| `--validation-provider` | `ollama` (default) or `openrouter` for hosted native decisions |
| `--validation-url`, `--validation-ollama-url` | Decision provider origin; defaults to http://localhost:11434 for Ollama or https://openrouter.ai for OpenRouter |
| `--validation-api-key-env` | Environment variable containing the selected provider's API key |
| `--validation-prompt` | UTF-8 file replacing review instructions |
| `--validation-source` | `original` (default) full source, or `comparison` text |
| `--validation-timeout` | Per-request timeout seconds (default 600) |
| `--validation-min-probability` | Minimum chosen-option probability; otherwise abstain (default 0.5) |
| `--validation-concurrency` | Bounded requests in flight (default 1) |
| `--validation-max-pairs` | Optional accepted-pair budget; exceeding it fails before validation I/O |
| `--validation-question-type` | `choice` (default), Boolean `noul`, or ordinal `score`; these have distinct contracts. |
| `--validation-positive-threshold` | Inclusive positive boundary in [0,1] for noul/normalized ordinal score (default 0.8); not a choice probability threshold. |
| `--validation-negative-threshold` | Inclusive negative boundary in [0,1] for noul/normalized ordinal score (default 0.2); must be below the positive boundary. |
| `--validation-context` | Require both saved and loaded local token context to equal this positive integer. Cloud contexts cannot be verified this way. |
| `--validation-review-band` | Annotate accepted pairs whose normalized headroom is at most this fraction in [0,1]; all primary matches are retained. Omit to review all accepted pairs. |
| `--validation-record-requests`, `--no-validation-record-requests` | Include exact provider requests in judgments (default off). Contains source; incompatible with `--no-include-source`. |
| `--classify-clones`, `--no-classify-clones` | Annotate accepted pairs as T1/T2/T3S/T3M/T3W (default off) |
| `--extraction-workers` | Positive source-worker count (default `1`); independent of `--workers` |
| `--pair-filter` | `none` (default), `size`, `bounds`, `identity`, `embedding`, or candidate plugin ID |
| `--filter-size-unit` | `characters`, `tokens` (default), `lines` |
| `--filter-size-factor` | Required symmetric relative size difference, in [0,1] |
| `--filter-embedding-backend` | `exact` (default), `chroma` |
| `--filter-embedding-distance` | Required inclusive cosine distance, in [0,2] |
| `--filter-model` | Explicit embedding filter model |
| `--filter-ollama-url` | Filter provider endpoint |
| `--filter-embedding-cache` | Filter vector-cache directory; empty disables caching |
| `--filter-model-digest` | expected embedding-filter model digest |
| `--filter-cache-identity` | explicit embedding-filter cache identity |
| `--filter-neighbors` | Chroma eligible neighbors per query (default 50) |
| `--filter-search-ef` | Chroma search effort (default 100) |
| `--filter-block-size` | Exact backend query block rows (default 128) |
| `--profile` | See the relevant manual section. Choices: `blind`, `comments`, `consistent`, `layout`, `raw`. |
| `--render` | comparison rendering (default: source); syntax requires an explicit threshold Choices: `source`, `syntax`. |
| `--brace-style` | syntax rendering opening-brace layout (default: separate) Choices: `separate`, `attached-control`. |
| `--line-filter` | syntax comparison-line filtering (default: none) Choices: `none`, `closing-braces`. |
| `--layout`, `--no-layout` | normalize line endings, trailing spaces, blank lines and indent |
| `--python-whitespace` | `source` (default) or `canonical` Python token spacing; canonical requires layout, source rendering, retained-literal preservation and an explicit detection threshold. |
| `--layout-literals` | literal handling during source layout: `preserve` (default, Python only) or `normalize`; retained-literal preservation requires an explicit detection threshold. Inactive without layout or with literal abstraction. |
| `--strip-comments`, `--no-strip-comments` | See the relevant manual section. |
| `--normalize-identifiers` | See the relevant manual section. Choices: `none`, `blind`, `consistent`. |
| `--normalize-literals`, `--no-normalize-literals` | See the relevant manual section. |
| `--preserve-calls` | keep selected call-site names when renaming identifiers (default: none) Choices: `none`, `capitalized`, `all`. |
| `--cpp-local-for-macros`, `--no-cpp-local-for-macros` | Opt-in local C++ for-macro recovery for full-method exact syntax comparisons with comment stripping. |
| `--cpp-stream-macros`, `--no-cpp-stream-macros` | Opt-in recovery of bare local C++ stream setup macros for the same comparison profile. |
| `--java-underscore-identifiers`, `--no-java-underscore-identifiers` | Opt-in underscore-identifier compatibility (default: false); Java/source or syntax rendering, explicit threshold, no inferred source version. |
| `--rust-try-macro`, `--no-rust-try-macro` | Opt-in `try!` macro syntax compatibility (default: false); Rust/source only with an explicit detection threshold. Records compatibility without inferring a source edition. |
| `--python-dialect` | `python2` (2.7), `python3` (host minor), or opt-in `python3-then-python2` whole-source syntax fallback. Unset preserves existing behaviour; detection requires an explicit threshold. |
| `--python-soft-keywords` | Python soft-keyword handling: `legacy` (default) or syntax-aware `syntax`. Identifier renaming in syntax mode requires an explicit threshold. |
| `--language` | See the relevant manual section. Choices: `c`, `c_sharp`, `cpp`, `go`, `java`, `javascript`, `python`, `rust`, `text`, `typescript`. |
| `--include` | relative include pattern; repeatable |
| `--exclude` | relative exclude pattern; repeatable |
| `--force-language` | parse selected files as this language, e.g. C++ .h headers Choices: `c`, `c_sharp`, `cpp`, `go`, `java`, `javascript`, `python`, `rust`, `text`, `typescript`. |
| `--encoding` | See the relevant manual section. |
| `--max-file-bytes` | See the relevant manual section. |
| `--cross-language`, `--no-cross-language` | See the relevant manual section. |
| `--output` | report directory, or '-' for JSON stdout |
| `--format` | See the relevant manual section. Choices: `json`, `html`, `bundle`. |
| `--overwrite`, `--no-overwrite` | See the relevant manual section. |
| `--include-source`, `--no-include-source` | See the relevant manual section. |
| `--groups` | See the relevant manual section. Choices: `none`, `connected-components`. |
| `--fail-on-clones` | See the relevant manual section. |


## CPU parallelism

`detect --workers N` or `[execution] workers = N` enables process-based primary
pair scoring. The default is 1, preserving in-process execution and plugin support.
CLI settings override TOML. Values must be positive integers (at most 61 on Windows).
More than one worker is supported for `exact`, `levenshtein`, `edit-distance`,
`line-lcs`, `nicad-lcs`, `token-jaccard`, `char-ngram-dice` and `tfidf-cosine`.
Unsupported primaries and `extract --workers N` with N > 1 fail before source reads.
Embedding providers and decision review retain their separate concurrency settings.

The parent prepares the comparator over the complete eligible corpus before
starting workers, so TF-IDF fitting does not change with process count. Workers
receive immutable comparison texts and fitted state once, then pairs of text
indices in batches of 256. At most two batches per worker are outstanding. Original
occurrence identities, candidate eligibility, thresholds, source spans and final
pair ordering are preserved. Worker errors abort the run and report publication;
queued jobs are cancelled and running batches finish before worker shutdown.

Processes use the portable spawn method. Programmatic callers enabling workers
must call detection under an `if __name__ == "__main__":` guard. Source extraction
uses `--extraction-workers`; that pool closes before scoring starts. Candidate
generation, secondary scoring, pair classification and report assembly remain
serial. Provider concurrency is independent. This option does not make an
approximate candidate strategy exhaustive or change discovery/size exclusions.

Each worker holds a copy of the prepared texts/representations; total memory can
grow with N. Accepted pairs and reports are still held in memory. Exact equality
and other cheap kernels may become slower due to dispatch and startup overhead.
Start with one worker, measure runtime and peak memory, then try 2, 4 and 8 within
your CPU allocation. On Linux, `taskset -c CPU_LIST ... --workers N` bounds the
parent and inherited worker affinity; select CPUs available to your job. No CPU
count is selected automatically and no model API is needed for CPU comparators.

Reports include requested workers, worker processes that returned scores, maximum
outstanding batches and aggregate worker scoring CPU seconds under
`statistics.execution`. Existing phase CPU clocks describe the parent process;
worker scoring CPU excludes process startup/preparation and is reported separately.
Very short batches may report zero CPU seconds at the platform clock resolution.
Wall phases may overlap during dispatch and must not be summed. Timing fields and
execution metadata naturally differ from serial runs; semantic outputs should agree.

### Exact Type-1 candidate indexing

`--pair-filter identity --primary nicad-lcs --threshold 0` groups complete
comparison line sequences before scoring. It preserves every eligible zero-distance
pair, including repeated occurrences, while avoiding comparisons between unequal
sequences. It supports reusable target queries and the usual language, root and
physical-overlap rules. Other primaries, thresholds and candidate options are rejected.
Primary scoring still runs through the serial or `--workers N` CPU execution path.
Large equal-code classes can still produce quadratic output.
