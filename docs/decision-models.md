# Native decision models

The default Ollama validator uses `POST /v1/systemone`, not generated chat text. Select a model
that advertises `decision` capability. Native capability and installed model digests
are checked before review, and identities are checked again afterwards. The client
never pulls models or changes a server's context settings implicitly.

See [runnable examples](examples.md#provider-backed-examples) for complete choice,
noul, ordinal-score and cloud configurations with prerequisites and expected output.

## Question types

`choice` is the existing three-alternative contract: clone, not_clone and uncertain.
The operating decision becomes uncertain when its selected option has probability
below `min_probability` (default 0.5). Provider distribution confidence is recorded
separately and is not the operating threshold.

`noul` returns a native Boolean probability. Optional criteria use the exact keys
`false` and `true`. The client maps p >= positive_threshold to clone and p <=
negative_threshold to not_clone. The open interval between them is uncertain.
The defaults are 0.8 and 0.2. They are operational examples, not calibrated values.
A native noul answer need not contain a confidence field.

`score` uses an ordered array of at least two criterion descriptions. Native levels
are numbered from zero. The client checks the returned level probabilities, legend
and expected score, then divides the score by the largest level to obtain a value
in [0,1]. It applies the same scalar decision interval. An expected ordinal score
is not a probability of cloning. The native answer and probability distribution
are preserved instead of inventing a clone-probability vector.

`min_probability` applies only to choice. The positive/negative thresholds apply
only to noul and score, and the constructor rejects a mixture. Different question
types change the task and probability space; compare them through a declared study.

## Ollama setup

Install and start [Ollama](https://ollama.com) on a server you can reach. Use
`ollama list` to select an installed tag, or explicitly pull a model you have
chosen. Check that `ollama show MODEL_NAME` lists `decision` under Capabilities
on the server you will use. The server must expose `POST /v1/systemone`. Confirm
that the tag supports your Ollama runtime, hardware, and required context.
Verify capacity with a representative input. Parameter count alone does not
establish that the model will fit at the required context.

## Context configuration

Inspect the installed tag's saved `num_ctx` with `ollama show --parameters
MODEL_NAME`. If the tag already has the expected saved context, use it directly.

On the measured Ollama 0.40.13 installation, System One ignored request
`options.num_ctx`. A saved model parameter overrides the service default.
If the selected tag needs a different saved context, create a separate tag on the
server. In the shell example below, set `decision_model` to the original
installed tag. The new tag sets the saved context and inherits the other
settings, including batch settings.
Choose a new alias name that does not already appear in `ollama list`.

```sh
(
  decision_model='your-installed-decision-model'
  context_alias='your-new-decision-alias:16k'
  modelfile=$(mktemp) || exit 1
  trap 'rm -f "$modelfile"' EXIT
  printf 'FROM %s\nPARAMETER num_ctx 16384\n' "$decision_model" > "$modelfile" || exit 1
  ollama create "$context_alias" -f "$modelfile"
)
```

Select your new alias for the run after creating it. Use
`expected_context_tokens = 16384` or `--validation-context 16384`. The client
checks the saved context before inference and the actual loaded context afterwards.
Use `ollama ps` to inspect a model's loaded context while it is resident.
A mismatch fails the run. It does not shorten source or silently retry with another
model. Model memory in `/api/ps` is informative; use nvidia-smi on the server for
actual device allocation. Successful allocation with a short request does not
validate a full-window workload.

Ollama may reuse an identical loaded model under another alias. The context check
accepts that entry only when its digest matches the requested alias's pinned
catalogue digest and its actual context matches the requirement. An exact loaded
name with a different or missing digest fails, as do ambiguous loaded identities.

The standard local Ollama URL is `http://localhost:11434`; pass
`--validation-ollama-url` or set `[validation].base_url` when your server uses
another address. Embedding and decision requests may use the same Ollama service
or separate services. For a remote server that listens only on its loopback
interface, establish a forward in your own environment, for example:

```sh
ssh -N -L 127.0.0.1:11434:127.0.0.1:11434 gpu-host
```

Replace `gpu-host` with an SSH host alias you control, keep the tunnel running,
and configure SemCloRe to use its local end. SemCloRe does not create or manage
SSH connections.

To configure separate embedding and decision endpoints and understand the
resource tradeoffs, see [using separate Ollama instances](manual.md#using-separate-ollama-instances).


## Cloud model identities

Cloud decision aliases such as `clef:27b-cloud` may return their remote model name,
for example `clef:27b`. The client accepts that name only when `/api/tags` explicitly
declares both `remote_host` and `remote_model` for the requested alias. It also
accepts the requested name or its explicit `:latest` form. It does not infer a
remote identity from a `-cloud` suffix or accept an arbitrary response name.

Records retain the requested `model`, catalogue `model_digest`, actual
`response_model` and, for cloud aliases, `remote_host` and `remote_model`. The
catalogue digest and declared routing are checked again after inference. A cloud
alias digest pins local routing metadata, not an immutable remote weight version.

Cloud review can run without an expected context. If `expected_context_tokens`
or `--validation-context` is supplied for a remote alias, preflight fails: local
saved parameters and `/api/ps` do not verify its remote context. Use a separately
declared cloud comparison rather than treating it as a verified-context local run.

## JEV through OpenRouter

Select `provider = "openrouter"` or `--validation-provider openrouter` to send
native decision requests to `https://openrouter.ai/api/alpha/decisions`.
This requires an OpenRouter key and credits, without a local Ollama server or
TypeSafe account. Review sends selected source snippets to both services.
The integration uses the existing bounded HTTP transport with no new dependency.

```toml
[validation]
enabled = true
provider = "openrouter"
models = ["typesafe/jev-1.14"]
api_key_env = "OPENROUTER_API_KEY"
question_type = "choice"
```

Supply the secret through the environment, not a committed TOML file. The CLI
equivalent is `--validate-pairs --validation-provider openrouter` together with
`--validation-api-key-env OPENROUTER_API_KEY`. See the
[complete runnable example](../examples/validation-openrouter.toml).
`--validation-url` (also available as the existing `--validation-ollama-url`)
overrides the provider origin. OpenRouter requires HTTPS; the native Decisions
path is appended to the origin. One run uses one provider, including consensus.

The hosted default is `typesafe/jev-1.14`, whose required response identity is
`typesafe/jev-1.14-20261014`. The other supported release is `typesafe/jev-1.13`,
requiring `typesafe/jev-1.13-20260917`. These exact mappings reject floating aliases,
Jev Router, unknown releases and unexpected dated identities. Every request
restricts routing to `typesafe` with `allow_fallbacks = false`; every response must
name `TypeSafe` as its upstream provider. No chat, model substitution or implicit
download is used. Supporting a new release requires an explicit mapping update.

The general OpenRouter model list need not list decision models, so it is not used
as an Ollama-style capability catalogue. These explicitly supported JEV releases
are selected by their native decision contract. Each response verifies the release
name and upstream, not the remote weights. There is no weight digest or local
saved/loaded context to inspect: `expected_model_digests`,
`expected_context_tokens` and `keep_alive` are rejected for this provider.

All three question types use the same rubric, threshold and answer-validation
contracts described above. JEV rounds probabilities and expected scores independently
to two decimal places. Distribution-sum and expected-score consistency checks allow
the corresponding accumulated rounding error for this provider only; native numbers
are preserved, not renormalized or recomputed. Ollama's existing stricter tolerances
are unchanged. Choice remains the default. All primary matches remain,
and provider failures abort publication. Primary thresholds, option order,
prompt fingerprints and score semantics are unchanged.

Requests are limited to **32,000 bytes of encoded JSON**, or the configured
`max_request_bytes` if smaller. This conservative short-input bound is below the
gateway's approximate text trigger for automatic long-context mode; it is not a
token count or verified remote context guarantee. Larger requests fail without
truncation. Long-context and image opt-ins are not supported by this integration.
See [OpenRouter's JEV context guidance](https://openrouter.ai/docs/guides/community/jev).

Judgments additionally retain `provider`, `upstream_provider`,
`expected_response_model`, `provider_request_id` and `cost_usd`; the original
`model`, `response_model`, token counts, native answer and request hash remain.
Statistics sum reported costs over unique successful requests, excluding reused
judgments. This is reported usage, not an invoice or a total for failed attempts.
Authentication headers are never recorded. HTTP 401/402/422 fail immediately;
429 and 5xx responses use bounded retries, with the transport's existing bounded
Retry-After handling. The endpoint is alpha; protocol tests do not establish clone
accuracy. See the [Decisions API reference](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request).

## Additional OpenRouter decision models

Five additional native models support `choice`, `noul` and `score`. Select them
explicitly with `--decision-model` or `[validation].models`; JEV remains the
OpenRouter default. They share the native endpoint and authentication above, with
one permitted upstream per model and no provider/model fallback.

| Requested model | Required response model | Upstream | Input USD / million tokens |
| --- | --- | --- | --- |
| `liquid/d1-ultra` | `liquid/d1-ultra-20261015` | Liquid | $0.042 |
| `liquid/d1.1` | `liquid/d1.1-20261027` | Liquid | $0.020 |
| `inception/mercury-decide` | `inception/mercury-decide-20260930` | Inception | $0.020 promotional ($0.040 listed regular price) |
| `perplexity/pplx-decider-v1.2` | `perplexity/pplx-decider-v1.2-20261016` | Perplexity | $0.020 |
| `perplexity/pplx-decider-flash-v1.2` | `perplexity/pplx-decider-flash-v1.2-20261016` | Perplexity | $0.010 |

Prices checked 31 October 2026; output is currently free for all five. JEV 1.14
lists $0.042 per million input tokens. Sources:
[Liquid d1.1](https://openrouter.ai/liquid/d1.1),
[D1 Ultra](https://openrouter.ai/liquid/d1-ultra),
[Mercury](https://openrouter.ai/inception/mercury-decide),
[Perplexity endpoint pricing](https://openrouter.ai/api/v1/models/perplexity/pplx-decider-v1.2/endpoints),
[Perplexity Flash endpoint pricing](https://openrouter.ai/api/v1/models/perplexity/pplx-decider-flash-v1.2/endpoints),
and [JEV](https://openrouter.ai/typesafe/jev-1.14).
D1 Ultra costs the same as JEV at these rates; it is not a lower-cost alternative.
Rates may change; recorded response costs are not an invoice or an accuracy claim.

Unlike JEV, the five additional models returned high-precision probability and
score values in synthetic contract probes. They use distribution-sum tolerance
0.0005 and expected-score tolerance 0.0005 times the number of levels. JEV's
separate rounding allowances do not apply, including when models are combined
in one run. Native values are preserved; ordinal scores remain distinct from
Boolean probabilities. Each response must match its exact dated identity and
upstream and supply valid request identity, token usage and cost metadata.

The product caps each new model's encoded request body at **65,536 bytes**, or
`max_request_bytes` if smaller. This operational byte ceiling is not a token limit,
a verified remote allocation or a full-window test. JEV retains its 32,000-byte
ceiling. Inputs are never truncated. All hosted models reject local weight-digest,
loaded-context and keep-alive settings. A response model name pins the declared
identity, not immutable remote weights. Images and automatic long-context opt-ins
remain outside this integration.

See [the runnable example](../examples/validation-openrouter-cheaper.toml) for
single-model selection or multi-model consensus, and the
[D1 Ultra example](../examples/validation-openrouter-ultra.toml) for Liquid's larger
decision model. Adding support does not change
primary thresholds or remove matches. Establish clone accuracy and any operating
policy in a separate pinned research study; keep existing study snapshots intact.

## Margin-band annotation routing

`review_band` is an optional fraction in [0,1] of the primary acceptance headroom.
For a distance d and cutoff t the native margin is t-d. For a similarity s it is
s-t. Divide by the distance from t to the strongest possible score. Zero is the
primary boundary and one is the strongest score. The primary comparator must have
a finite strongest endpoint when a review band is configured. A distance can
have an unbounded upper domain if its minimum is finite.

Only accepted pairs within the band are sent to the model. Higher-margin pairs
retain their original primary match and get `validation.decision = not_reviewed`.
JSON records retain native and normalized margins. Statistics distinguish primary
matches, selected pairs, skipped pairs and actual distinct review requests. A band
of zero reviews exact boundary matches, not an unconditional bypass.

All primary matches remain in the report. This routing option saves annotation
calls; it does not enable an automatic rejection policy or recover primary misses.
The maximum-pair limit is applied to the selected review population.

## Records and limits

Each judgment records the question type, native answer, model digest, operating
value, decision basis, decision margins, native timing and local CPU time. A request
SHA-256 identifies the exact UTF-8 JSON serialisation sent by the transport. Set
`record_requests = true` to include the full body with original snippets and rubric.
Authentication headers are never part of that body. Source confidentiality still
applies to exported reports containing code.

Choice uncertainty, scalar intervals, skipped review and transport failures remain
distinct. Provider errors are fail-fast in the product. A research runner requiring
partial progress must persist each successful operation and each failure separately.
No native probability or score is claimed to be calibrated correctness.

Request recording includes source text and cannot be combined with
`--no-include-source` / `report.include_source = false`. This conflict is rejected
before provider calls, including when validation is disabled.
