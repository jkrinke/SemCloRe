# Pair validation with decision models

`--validate-pairs` asks native decision models to score each accepted clone pair.
It uses Ollama's **System One** endpoint (`POST /v1/systemone`), not chat or generated
JSON. The supplied alternatives are `clone`, `not_clone` and `uncertain`.
The default Ollama model is `d3:9b-q8_0`. Hosted JEV, Liquid, Mercury and Perplexity decisions are also available through
[OpenRouter setup](decision-models.md#jev-through-openrouter), using native Decisions
requests with the same annotation policy. Other installed decision models, including suitable
KEV variants, can be selected. General chat and embedding models are rejected by
the capability check; no fallback or automatic model download occurs.

```sh
semclore detect ./project --profile blind --primary nicad-lcs --threshold 0.3 --validate-pairs --decision-model d3:9b-q8_0 --validation-ollama-url http://localhost:11434 --output validated-report
```

All primary matches remain in the report, including those judged `not_clone`.
Validation does not change candidate retrieval, primary acceptance, secondary
scores, structural T1/T2/T3 labels or `--fail-on-clones`. This preserves evidence
for comparing the detector with the decision model. It is an optional annotation,
not an independently established precision estimate or equivalence proof.

## Ollama setup

See [Ollama setup](decision-models.md#ollama-setup) for selecting an installed
model and [context configuration](decision-models.md#context-configuration) for
saved context and remote-server setup. Validation sends whole source snippets.

## Larger context windows

Set `decision_model` to an installed tag with the required saved context,
or create a separate tag using the [context alias recipe](decision-models.md#context-configuration).
For a verified 16,384-token context, run:

```sh
decision_model='your-installed-decision-model'
semclore detect ./project --validate-pairs --decision-model "$decision_model" \
  --validation-context 16384 --output validated-16k
```

SemCloRe checks the saved context before inference and the actual loaded context
afterwards.

## Prompt and source selection

The default review rubric uses the run's `--target`:

- `structural`: substantive common implementation structure, allowing renaming,
  literal changes and near-miss edits; shared boilerplate alone is insufficient.
- `functional`: substantive shared core functionality, including partial/shared
  algorithms with different structure. Related domains or names alone are insufficient.

Functional equivalence is neither required nor inferred. Both targets ask the model
to distinguish evidence against cloning from insufficient implementation/context.
The default criteria explicitly reserve `uncertain` for missing core helper
implementations or other insufficient evidence.

A UTF-8 file replaces the review instructions:

```sh
semclore detect ./project --primary nicad-lcs --threshold 0.3 --validate-pairs --validation-prompt ./review.txt --output custom-validation
```

Copy [the example prompt](../examples/validation-prompt.txt) as a starting point.
The file is literal text: braces and code examples are not template expressions.
SemCloRe adds a fixed instruction to treat source/comments/strings as data rather
than review instructions. This instruction is a defense, not a guarantee of
resistance to adversarial source. The decision model receives a structured state
containing target, unit kind, languages and the two snippets. Paths, primary scores,
secondary scores and computed clone types are excluded to reduce anchoring.
There is no generated rationale: native decision heads score alternatives.

Default `--validation-source original` sends the original **full method/file**, even
when detection uses body scope or blind normalization. This retains behaviorally
important names/literals. `--validation-source comparison` instead sends the exact
comparison texts and their representation settings; information lost through
normalization may make semantic judgments unreliable. `--no-include-source` affects
report publication, not the explicitly selected provider's input.

## Probability rule and multiple models

Each model returns a choice, three option probabilities and distribution confidence.
The client validates finite probabilities in [0,1], sum-to-one within rounding
tolerance, consistency of the chosen maximum, model identity and token usage.
It rejects malformed responses; they are not converted into non-clones.

The reported per-model `decision` is its choice if that option's probability is at
least `--validation-min-probability` (default 0.5), otherwise `uncertain`.
The unchanged native choice and probability distribution remain available.
Probability scores are not calibrated for clone detection by this implementation.
`distribution_confidence` is the provider's distribution-concentration statistic,
not the probability that the decision is correct. The operating threshold is
independent of all primary/calibrated similarity thresholds.

Repeat `--decision-model` to get separate judgments:

```sh
semclore detect ./project --primary nicad-lcs --threshold 0.3 --validate-pairs --decision-model d3:9b-q8_0 --decision-model kev:9b-q4_K_M --output consensus-report
```

Both models must already be installed and support decisions. A unanimous judgment
is the pair's aggregate decision; disagreement or any abstention gives `uncertain`.
Probabilities from different models are not averaged. Model work is grouped to
avoid repeatedly alternating large weights on a small GPU. Protocol/consensus tests
cover multiple models offline. Live availability and capabilities depend on the
configured server; examples do not establish model accuracy. See the
[native decision-model contracts](decision-models.md) for local and cloud identities.

## Configuration and bounds

[The runnable TOML example](../examples/validation.toml) includes the input and
comparator sections. A validation table can contain:

```toml
[validation]
enabled = true
models = ["d3:9b-q8_0"]
base_url = "http://localhost:11434"
prompt_file = "validation-prompt.txt"
source = "original"
min_probability = 0.5
timeout_seconds = 600
max_retries = 2
concurrency = 1
max_pairs = 1000
max_request_bytes = 65536
max_response_bytes = 1000000
keep_alive = "5m"
# Optional authentication: api_key_env = "OLLAMA_DECISION_API_KEY"
# Optional immutable model pin; keys must exactly match configured model names:
# expected_model_digests = { "d3:9b-q8_0" = "YOUR_INSTALLED_MODEL_DIGEST" }
```

Use `prompt = "..."` for inline instructions instead of `prompt_file`.
`[validation.criteria]` can override the descriptions under the three required
keys `clone`, `not_clone`, `uncertain`, including their insertion order. The
prompt fingerprint includes that order, since option order can affect decisions.
Extra labels and generation controls are not supported. Changing the rubric,
criteria, target or model changes the meaning of validation; assess it again.

TOML prompt paths resolve beside the config; `--validation-prompt` resolves from
the working directory and overrides an inline/file TOML prompt. All other CLI
validation values override TOML. `--no-validate-pairs` disables configured validation
while retaining its settings. Model/prompt options alone do not enable validation.
`extract` does not read the rubric or contact decision providers.

`--validation-max-pairs` is an optional workload budget: exceeding it fails before
provider access, rather than sampling pairs silently. `--validation-concurrency`
defaults to 1; keep that setting for the validated D3 setup. Larger concurrency
requires checking backend support and memory. Work is submitted in bounded batches;
identical ordered language/source pairs share judgments within one run. No persistent
decision cache is implemented. Reversing snippets is a different request, and neither
model nor client promises position-invariant scores.

HTTP requests use timeouts, bounded retries/responses, optional authentication and
redirect refusal. Native local System One bounds text/schema at 64 KiB and rejects
context overflow. The client additionally bounds the encoded request body and
never silently shortens source. Provider/model failures abort report publication.
If no primary pairs are accepted, no decision-provider requests are made.

## Results and timing

Each accepted JSON pair gets `validation`, containing aggregate `decision` and an
array `judgments`. A judgment records model/digest, native `model_choice`, the
thresholded `decision`, three `probabilities`, `distribution_confidence`, native
input/output token usage, request wall seconds and whether the result was reused.
HTML adds a Validation column and a per-pair details block.

`statistics.validation` records requested/verified models, effective prompt/criteria
SHA-256, source basis, minimum probability, decision counts, unique requests, reused
judgments, HTTP attempts/retries and actual token totals. Token totals count each
unique provider request once; reused per-pair records repeat its usage for provenance.
Custom prompt contents are not copied into public configuration; keep the actual
rubric file for reproducibility. Model digests are checked before and after scoring,
and optional pins are enforced. This detects tag changes at those boundaries,
not arbitrary transient server changes between checks.

`validation_preparation` and `validation_scoring` capture inclusive wall/local CPU
seconds. Preparation includes input deduplication and model discovery; scoring
includes provider inference/transport. Per-request wall time includes model loading,
network and response parsing. Remote GPU/CPU time is not local process CPU. Default
runs perform zero validation work. These phases are nested in query execution/total
and must not be added to their parents.

Native protocol checks establish compatibility, not clone accuracy. Use an
explicitly evaluated model and decision policy for your intended workload.

## Additional native primitives and routing

Version 0.2 adds noul and ordinal score questions, explicit scalar uncertainty
intervals, expected-context checks and accepted-margin annotation routing.
See [native decision models](decision-models.md) for their distinct contracts,
configuration examples and request-recording options. The existing choice behaviour
remains the default. None of these options establishes behavioural equivalence.
