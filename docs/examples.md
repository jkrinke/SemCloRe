# Runnable examples

Run these commands from the product repository root after installing into `.venv`
as described in the [README](../README.md#install). Method examples need the
`parsing` extra. TOML paths resolve relative to the configuration file; positional
source paths and CLI output paths resolve relative to your working directory.

## Offline comparisons

Start with the three small authored functions in `examples/file-demo`:

```sh
.venv/bin/semclore detect examples/file-demo --min-lines 1 --profile comments --primary levenshtein --threshold 0.8 --output -
.venv/bin/semclore detect --config examples/candidates.toml --output -
.venv/bin/semclore detect --config examples/between.toml --output -
```

The first two commands extract three units and accept one pair: the two increment
functions. The between-mode example extracts two units from separate file roots
and accepts their single comparison with an exact score of 1. To compare projects,
override those two roots:

```sh
.venv/bin/semclore detect ./projectA ./projectB --config examples/between.toml --output cross-project
```

This creates JSON and HTML reports in a new `cross-project` directory. The number
of matches depends on your source. Review `results.json` and open `index.html`;
use `--overwrite` explicitly if replacing an existing report is intended.

Other local configurations:

| Configuration | Command and expected result |
| --- | --- |
| [semclore.toml](../examples/semclore.toml) | `.venv/bin/semclore detect --config examples/semclore.toml --output - --format json` compares methods in the product's `src` tree; counts depend on the checkout. |
| [files.toml](../examples/files.toml) | `.venv/bin/semclore detect --config examples/files.toml --output - --format json` compares whole files in `src`; counts depend on the checkout. |
| [python-soft-keywords.toml](../examples/python-soft-keywords.toml) | `.venv/bin/semclore detect examples/file-demo --config examples/python-soft-keywords.toml --output -` extracts three units and accepts one pair. Supply your own source root to try identifiers named `match`, `case`, `type` or `_`. |

`--output -` writes JSON to stdout. Use `--format json` when overriding a
configuration that explicitly requests both JSON and HTML, as in `semclore.toml`.
The soft-keyword example is opt-in and uses an explicit exact-match threshold;
it does not reuse historical calibrated cutoffs for the new representation.

## Provider-backed examples

These examples require an already installed model, the advertised native
capability, and a reachable endpoint. No model is downloaded implicitly. Follow
[decision-model setup](decision-models.md) for local aliases and optional remote
access. Ollama examples use the standard local endpoint at
`http://localhost:11434`; change the example configuration URL if your server
uses another address. Embedding and decision requests may share one Ollama service.
Validation sends selected source snippets to the configured provider, and the
cloud example sends them to the remote service.

[embeddings-openrouter.toml](../examples/embeddings-openrouter.toml) demonstrates
hosted embedding comparison with an explicit threshold and API key environment
variable. It sends source text to OpenRouter and requires `OPENROUTER_API_KEY`.
See [OpenRouter embedding setup](manual.md#openrouter-embedding-models) for cache
identity, provenance and the candidate-filter limitation.

Set `decision_model` to the exact tag from `ollama list` and run the desired
example. The command overrides the placeholder in the TOML file. You can
also set `[validation].models` in the file.

```sh
decision_model='your-installed-decision-model'
.venv/bin/semclore detect --config examples/validation-typed.toml \
  --decision-model "$decision_model" --output -
```

For a 16K example, use an installed tag that supports the requested question type
and has a saved `num_ctx` of 16384. SemCloRe also checks the loaded context.
See the [context setup](decision-models.md#context-configuration) if the original
tag needs a different saved context.

Choose the configuration file for the question type and provider:

| Configuration | Prerequisite and expected output |
| --- | --- |
| [validation.toml](../examples/validation.toml) | Installed tag supporting native choice. Three units, one primary pair, with a choice judgment. |
| [validation-16k.toml](../examples/validation-16k.toml) | Installed tag supporting native choice with verified 16K context. Three units, one primary pair, with a choice judgment. |
| [validation-typed.toml](../examples/validation-typed.toml) | Installed tag supporting native noul with verified 16K context. Three units, three primary pairs; the demo's review band of 1 includes all of them. Exact recorded requests contain source text. |
| [validation-score.toml](../examples/validation-score.toml) | Installed tag supporting native score with verified 16K context. Three units, one primary pair, with ordered levels 0–2. The expected score is normalized by 2 for thresholding; it is not a probability of cloning. |
| [validation-cloud.toml](../examples/validation-cloud.toml) | Installed, authenticated `clef:27b-cloud` alias advertising decision capability and explicit remote routing. Three units, one primary pair, with a choice judgment. No expected context is set because remote context cannot be verified locally. |

For hosted JEV, use [validation-openrouter.toml](../examples/validation-openrouter.toml)
with `OPENROUTER_API_KEY`. It sends the synthetic demo's one primary pair through
OpenRouter to TypeSafe without an Ollama server.
[validation-openrouter-cheaper.toml](../examples/validation-openrouter-cheaper.toml)
reviews the same pair with Liquid d1.1, Mercury Decide and both Perplexity Decider
V1.2 models. It makes four requests per pair and retains each judgment; disagreement
produces an uncertain aggregate. To run one model, override the model list:

```sh
.venv/bin/semclore detect --config examples/validation-openrouter-cheaper.toml --decision-model liquid/d1.1 --output -
```

For D1 Ultra alone, use
[validation-openrouter-ultra.toml](../examples/validation-openrouter-ultra.toml).
It sends one judgment request per primary pair to Liquid. D1 Ultra currently costs
the same per input token as JEV; the cheaper-model example remains unchanged.

All OpenRouter configurations require `OPENROUTER_API_KEY`. Prices and provider-specific
limits are listed in [the model guide](decision-models.md#additional-openrouter-decision-models).

Pair counts describe the deterministic primary detector. Model answers can vary;
no particular positive judgment or model accuracy is promised. The example scalar
thresholds are illustrative. All primary matches remain in the report, including
pairs marked negative, uncertain or skipped by review routing. Provider errors
abort validation rather than being reported as negative judgments.

For an offline check of the primary output, append `--no-validate-pairs` to a
decision example command. This does not test provider capability, identity or
context. In particular, `--no-include-source` cannot be combined with request
recording even when validation is disabled; also use
`--no-validation-record-requests` if omitting source.

The [embedding example](../examples/embeddings.toml) adds an independent cosine
score to primary matches:

```sh
.venv/bin/semclore detect --config examples/embeddings.toml --output - --format json
```

It requires the explicitly installed `jina-code-embeddings:1.5b-last` embedding
model, or an explicit model override. Expect accepted pairs with an
`ollama-cosine` secondary score; its numeric value depends on the model. Cache
reuse requires an immutable identity, and a discovered digest is verified again
before new vectors are persisted. See [embedding configuration](manual.md#use-an-embedding-server).

The offline test suite checks example paths, decision configuration contracts,
primary pair counts and CLI-reference coverage. It does not contact providers or
claim that these example models are installed on your server.
