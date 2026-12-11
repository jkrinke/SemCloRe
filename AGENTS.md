# SemCloRe product repository

This repository contains the independent product, tests, examples and operational
documentation. Read README.md and docs/developer.md before continuing. Keep
research work outside the product repository.

- Do not add benchmark corpora, evaluation harnesses/results, papers or historical
  audit material to this product. Synthetic unit fixtures and quality checks belong here.
- Maintain backwards-compatible choice annotations. Native noul and score use
  different contracts; an ordinal score is not a Boolean probability.
- Do not use /api/chat or /api/generate as a fallback for decision models. Do not
  pull models implicitly. Saved num_ctx and actual loaded contexts must be checked
  when the user requests an expected context. Request num_ctx is not a substitute.
- Review routing annotates selected accepted pairs and retains all primary matches.
  Do not silently change primary thresholds, remove uncertain pairs, or apply a
  fitted paper policy as a new default.
- Preserve source/representation/model identities and the minimal operational
  threshold catalogue. Recalibration needs evidence and a separate research study.
- Preserve fail-fast provider semantics and distinguish errors from model abstention.
  Research runners may persist failures but must not convert them to non-clones.
- Use the local .venv. Run scripts/check.py after meaningful code changes and
  appropriate package smoke tests for packaging changes. Explain any skipped check.
- Every behavioural change must be covered by tests. Bug fixes must include a
  regression test. Documentation-only changes do not require new tests.
- Before submitting a product PR, have OpenCode v2 review the proposed diff using
  `opencodex/ollama-cloud/deepseek-v4.1-flash:1017` and address actionable findings.
  Include the focused product diff, relevant synthetic test code and check results
  in the review packet. See the [review workflow](docs/developer.md#pre-pr-review).
- Make code readable with explanatory comments and docstrings. Explain the intent,
  non-obvious decisions, invariants, failure boundaries and interactions between
  stages, especially in parsing, normalization and provenance code. Keep these
  explanations current when changing behaviour; avoid merely restating operations.
- Research code must pin a product source/package snapshot for a locked study.
  Coordinate interface changes with study maintainers and preserve sealed snapshots.
- Use semantic versioning for future releases: major for breaking changes, minor
  for backwards-compatible features and patch for fixes. Use PEP 440 development
  versions in Python metadata (for example, 0.4.0.dev0); preserve existing tags.
  During development, retain the current development version across PRs.
  Change the product release target only at the owner's request during release
  preparation. Version representation schemas and fingerprints independently.
- Do not commit, push or publish unless the user asks. The owner must select the
  distribution licence before a public release.
